#!/usr/bin/env python3
"""Checks the mechanical code style rules of CLAUDE.md (rule 4) in C++ and CUDA files.

  python3 tools/check_style.py [--fix] [files...]     (no files: everything under src/, tests/, benchmarks/)
  python3 tools/check_style.py --hook                 (Claude Code PostToolUse hook: the edited file, from stdin)

- Every blank line carries tabs equal to the brace depth it is in (empty at depth 0).
- Indentation starts with tabs: no line starts with a space (inside block comments it may).
Braces inside strings, character literals and comments do not count. --fix rewrites the blank lines
(indentation is reported only). Exit code 1 if anything is wrong (after --fix: if anything is left).
"""

import contextlib
import io
import json
import pathlib
import re
import sys

SUFFIXES = {".hpp", ".cpp", ".cu", ".cuh", ".h"}
DIRECTORIES = ["src", "tests", "benchmarks"]
# String and character literals, line comments, and the two ends of a block comment.
TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//.*|/\*|\*/')


def code_part(line, in_block_comment):
	"""The line without literals and comments, and whether a block comment is still open after it."""
	parts = []
	position = 0
	for match in TOKEN.finditer(line):
		token = match.group()
		if in_block_comment:
			in_block_comment = token != "*/"
		else:
			parts.append(line[position:match.start()])
			if token.startswith("//"):
				return "".join(parts), False
			in_block_comment = token == "/*"
		position = match.end()
	if not in_block_comment:
		parts.append(line[position:])
	return "".join(parts), in_block_comment


def check_lines(lines):
	"""(fixed lines, problems as (line number, message))."""
	depth = 0
	in_block_comment = False
	fixed = []
	problems = []
	for number, line in enumerate(lines, start=1):
		if line.strip() == "":
			want = "\t" * depth
			if line != want:
				problems.append((number, f"blank line should be {depth} tab(s), is {line!r}"))
			fixed.append(want)
			continue
		if line.startswith(" ") and not in_block_comment:
			problems.append((number, "indentation starts with a space, not a tab"))
		code, in_block_comment = code_part(line, in_block_comment)
		depth += code.count("{") - code.count("}")
		fixed.append(line)
	return fixed, problems


def default_files():
	files = []
	for directory in DIRECTORIES:
		files += [p for p in sorted(pathlib.Path(directory).rglob("*")) if p.suffix in SUFFIXES]
	return files


def run_hook():
	"""Fixes the file a Claude Code Edit or Write just changed (path in the hook's JSON on stdin). Problems
	--fix cannot repair go to stderr with exit code 2, which Claude Code shows to Claude."""
	try:
		path = pathlib.Path(json.load(sys.stdin)["tool_input"]["file_path"])
	except (ValueError, KeyError, TypeError):
		return 0
	if path.suffix not in SUFFIXES or not path.is_file():
		return 0
	output = io.StringIO()
	with contextlib.redirect_stdout(output):
		remaining = main(["--fix", str(path)])
	left = [line for line in output.getvalue().splitlines() if "blank line" not in line]
	if remaining:
		print("check_style.py: blank-line tabs fixed; still to fix by hand:\n" + "\n".join(left), file=sys.stderr)
		return 2
	return 0


def main(arguments):
	if arguments == ["--hook"]:
		return run_hook()
	fix = "--fix" in arguments
	files = [pathlib.Path(a) for a in arguments if a != "--fix"] or default_files()
	remaining = 0
	for path in files:
		text = path.read_text()
		lines = text.split("\n")
		ending = lines.pop() if lines and lines[-1] == "" else None
		fixed, problems = check_lines(lines)
		for number, message in problems:
			print(f"{path}:{number}: {message}")
		if fix:
			path.write_text("\n".join(fixed) + ("\n" if ending is not None else ""))
			remaining += sum(1 for _, message in problems if not message.startswith("blank line"))
		else:
			remaining += len(problems)
	return 1 if remaining else 0


if __name__ == "__main__":
	sys.exit(main(sys.argv[1:]))
