"""Read embedding-manifest entries for tools/embed_all.sh.

Subcommands take the manifest path first: list, runnable, exists <target>,
get <target> <field>, path <target> <field>, and show <target>.
path expands environment variables; get prints the raw value.
"""
import json
import os
import string
import sys


def expand(value):
    """Expand ${VAR} placeholders from the environment. Unset vars are left alone."""
    return string.Template(str(value)).safe_substitute(os.environ)


def flatten(value):
    """Manifest prose fields are lists of lines; join them for shell consumption."""
    if isinstance(value, list):
        return " ".join(str(v) for v in value)
    return str(value)


def main():
    manifest_path, cmd = sys.argv[1], sys.argv[2]
    targets = json.load(open(manifest_path))["targets"]

    if cmd == "list":
        print(f"{'TARGET':<22} {'RUNNABLE':<9} {'PREPEND-M':<14} DESCRIPTION")
        print("-" * 100)
        for name, rec in targets.items():
            print(f"{name:<22} {str(bool(rec.get('runnable'))):<9} "
                  f"{rec.get('prepend_m', '-'):<14} {rec.get('description', '')[:52]}")
        print("\n--run is required to execute; the default is a dry run.")
        return

    if cmd == "runnable":
        for name, rec in targets.items():
            if rec.get("runnable"):
                print(name)
        return

    name = sys.argv[3]
    if cmd == "exists":
        sys.exit(0 if name in targets else 1)

    rec = targets.get(name)
    if rec is None:
        sys.exit(f"no such target: {name}")

    if cmd == "show":
        print(json.dumps(rec, indent=2, ensure_ascii=False))
        return

    field = sys.argv[4]
    value = rec.get(field)
    if value is None:
        print("None")
    elif cmd == "path":
        print(expand(value))
    else:
        print(flatten(value))


if __name__ == "__main__":
    main()
