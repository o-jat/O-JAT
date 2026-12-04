"""Create an isolated native source tree with HanDyVQA task prompts."""
import argparse
from pathlib import Path
import shutil


def prepare(source, target):
    source, target = Path(source), Path(target)
    if target.exists():
        raise FileExistsError(target)
    shutil.copytree(source, target, symlinks=True, ignore=shutil.ignore_patterns(
        '.git', '__pycache__', 'thirdparty', 'exports', 'tests', 'handyvqa_validation_download'))
    (target / 'thirdparty').symlink_to(source / 'thirdparty', target_is_directory=True)
    (target / 'task_runtime.py').write_text(
        '"""Evaluation transport; native observations retain their original parsers."""\n'
        'from gu_sft.ovad_protocol import ask, assert_no_errors\n')
    (target / 'task_prompts.py').write_text('from gu_sft.ovad_prompts import *\n')

    def replace(name, old, new):
        path = target / name
        text = path.read_text()
        if text.count(old) != 1:
            raise ValueError('Expected one patch location: ' + name + ': ' + old)
        path.write_text(text.replace(old, new))

    # A valid empty grounding/uncertain identity is not a formatting failure.
    # Keep it as uncertainty instead of starting nested response-retry loops.
    replace('distill_handyvqa.py', 'if not result["question_relevant_entities"]:',
            'if not result["question_relevant_entities"] and os.environ.get("OVAD_BLIND_REQUIRED") != "1":')
    replace('task_tracking_guard.py', 'for _ in range(2):', 'for _ in range(1):')
    # Native bbox/object/tracking responses are parsed by their original
    # callers. Caption/FPS likewise retains native CAPTION/FPS tags.
    replace('pipeline.py', '''            from task_data import loads
            value = loads(ask(prompt, image_paths or [], client=self.client, model=self.model, name="caption"))
            if (not isinstance(value, dict) or set(value) != {"caption", "fps"}
                    or not isinstance(value["caption"], str) or not value["caption"].strip()
                    or type(value["fps"]) is not int or not 2 <= value["fps"] <= 10):
                raise ValueError("Expected a nonempty caption and an integer FPS from 2 to 10")
            return f'<CAPTION>{value["caption"]}</CAPTION><FPS>{value["fps"]}</FPS>'
''', '''            return ask(prompt, image_paths or [], client=self.client, model=self.model, name="caption")
''')
    # Native tracking catches some ordinary observation exceptions. Escalate an
    # exhausted VLM budget immediately rather than continuing other frame calls.
    path = target / 'TubeletGraph/vlm/prompt_vlm.py'
    text = path.read_text()
    # Indentation differs between the two native handlers.
    import re
    text = re.sub(r'(?m)^( +)except Exception as e:\n',
        lambda m: m[1] + 'except Exception as e:\n' + ''.join(m[1] + line + '\n' for line in [
            '    if os.environ.get("OVAD_TASK_CONTEXT"):',
            '        from task_data import read', '        from task_runtime import assert_no_errors',
            '        assert_no_errors(read(os.environ["OVAD_TASK_CONTEXT"])["sample_dir"])']), text)
    path.write_text(text)
    print(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True)
    p.add_argument('--target', required=True)
    args = p.parse_args()
    prepare(args.source, args.target)


if __name__ == '__main__':
    main()
