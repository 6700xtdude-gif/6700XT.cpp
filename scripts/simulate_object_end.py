"""Mirror n22_serve JsonObjectEnd on a captured pi body, before and after fix."""
import json
import sys

obj = json.load(open(sys.argv[1], encoding="utf-8"))
body = json.dumps(obj, separators=(",", ":"))
key = body.find('"messages"')
arr = body.find("[", key)
i = arr + 1
obj_start = body.find("{", i)


def object_end(s, start, nested_arrays=False):
    in_str = False
    depth = 0
    for k in range(start, len(s)):
        c = s[k]
        if in_str:
            if c == "\\" and k + 1 < len(s):
                k += 1
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif nested_arrays:
            if c in "{[":
                depth += 1
            elif c in "}]":
                depth -= 1
                if depth == 0:
                    return k + 1
        elif c == "}":
            return k + 1
    return -1


first_end = object_end(body, obj_start)
user_start = body.find("{", first_end)

for nested in (False, True):
    end = object_end(body, user_start, nested)
    seg = body[user_start:end]
    print(f"nested_arrays={nested} end={end} seg={seg[:150]}")
    print(f"  contains closing ']'? {']' in seg}")
