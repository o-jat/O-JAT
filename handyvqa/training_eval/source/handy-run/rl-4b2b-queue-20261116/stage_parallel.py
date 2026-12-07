"""Overlap separate resident tool groups without cohort-wide stage barriers."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import copy
from batch_engine import BatchEngine, QuestionClock, REAL_MONOTONIC


class StageParallelEngine(BatchEngine):
    """One general queue (prepare/orchestrator), one specialist queue, one policy lane.

    The worker additionally fences policy calls against the tool group sharing
    its GPU. A question has at most one outstanding operation and cannot advance
    to a later stage until its own prerequisites are complete.
    """

    def run(self, rows):
        previous_time = self.core.time
        self.core.time = self.clock
        questions = []
        try:
            for row in rows:
                q = dict(row=row, clock=QuestionClock(self.clock_mode), result=None,
                         partial={}, pending=None)

                def save(record, q=q):
                    q['partial'] = copy.deepcopy(record)
                    self.checkpoint(q, record)

                def generate(prompt, *, deadline=None, mode='normal', q=q):
                    value, elapsed = self.policy(q, prompt, mode)
                    q['clock'].charge(elapsed)
                    return value

                with self.clock.using(q['clock']):
                    q['steps'] = self.core.rollout_steps(
                        row, generate, max_turns=8, deadline=q['clock'].started+3600,
                        on_checkpoint=save)
                questions.append(q)

            def advance(q, observation=None, error=None, initial=False):
                with self.clock.using(q['clock']):
                    try:
                        action = (next(q['steps']) if initial else q['steps'].throw(error)
                                  if error is not None else q['steps'].send(observation))
                        return 'tool', action
                    except StopIteration as done:
                        return 'done', done.value
                    except self.core.QuestionTimeout as exc:
                        return 'done', dict(q['partial'], valid=False, error=str(exc),
                                            stop_reason='question_timeout')

            def finish(q, result):
                result.update(timeout_clock='active_execution' if self.clock_mode == 'active' else 'monotonic_wall',
                              active_seconds=q['clock'].used,
                              wall_elapsed_seconds=REAL_MONOTONIC()-q['clock'].started,
                              scheduling_wait_excluded=self.clock_mode == 'active',
                              scheduling='stage_parallel_resident_groups')
                q['result'] = result
                self.commit(q, result)
                self.progress(q, 'complete')

            with ThreadPoolExecutor(max_workers=1) as policies, \
                 ThreadPoolExecutor(max_workers=1) as general, \
                 ThreadPoolExecutor(max_workers=1) as specialist:
                pending = {}

                def submit_policy(q, **kwargs):
                    self.progress(q, 'policy_queued')
                    pending[policies.submit(advance, q, **kwargs)] = (q, 'policy')

                def submit_phase(q, phase):
                    self.progress(q, phase+'_queued')
                    pool = specialist if phase == 'track' else general
                    pending[pool.submit(self.run_phase, phase, [q])] = (q, phase)

                for q in questions:
                    submit_policy(q, initial=True)
                while pending:
                    finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        q, phase = pending.pop(future)
                        try:
                            result = future.result()
                        except Exception as exc:
                            if phase == 'policy':
                                raise
                            submit_policy(q, error=exc)
                            continue
                        if phase == 'policy':
                            kind, value = result
                            if kind == 'done':
                                finish(q, value)
                            else:
                                q['pending'] = value
                                self.progress(q, 'prepare_queued')
                                pending[general.submit(self.prepare_tool, q, *value)] = (q, 'prepare')
                        elif phase == 'prepare':
                            q['clock'].charge(result['active_seconds'])
                            if result.get('error') is not None:
                                submit_policy(q, error=result['error'])
                            elif result.get('context') is not None:
                                q.update(context=result['context'],
                                         track_active_seconds=result['active_seconds'],
                                         tool_env=result['env'], tool_response=result['response'])
                                submit_phase(q, 'track')
                            else:
                                submit_policy(q, observation=result['observation'])
                        else:
                            if len(result) != 1:
                                raise ValueError('Single-question stage returned an invalid result count')
                            result = result[0]
                            q['clock'].charge(result['active_seconds'])
                            q['track_active_seconds'] += result['active_seconds']
                            if result.get('error') is not None:
                                submit_policy(q, error=result['error'])
                            elif phase == 'track':
                                q['native'] = result['value']
                                submit_phase(q, 'orchestrator')
                            else:
                                submit_policy(q, observation=result['value'])
                if any(q['result'] is None for q in questions):
                    raise RuntimeError('Stage pipeline has unfinished questions without queued work')
            return [q['result'] for q in questions]
        finally:
            for q in questions:
                q['steps'].close()
            self.core.time = previous_time
