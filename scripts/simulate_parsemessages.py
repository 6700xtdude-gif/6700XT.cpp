"""Mirror n22_serve.cpp JsonString()/ParseMessages() on a captured pi request."""
import json
import sys

path = sys.argv[1]
obj = json.load(open(path, encoding="utf-8"))
body = json.dumps(obj, separators=(",", ":"))


def json_string(body, key, start=0):
    pat = '"' + key + '"'
    k = body.find(pat, start)
    if k < 0:
        return None
    colon = body.find(":", k + len(pat))
    if colon < 0:
        return None
    q = body.find('"', colon)
    if q < 0:
        return None
    out, i = [], q + 1
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 1 < len(body):
            i += 1
            out.append({"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\", "/": "/"}.get(body[i], body[i]))
        elif c == '"':
            break
        else:
            out.append(c)
        i += 1
    return "".join(out)


# Segment for the last message, same slicing idea as ParseMessages.
last = body.rfind('{"role"')
seg = body[last:]
print("raw user segment:", seg[:180])
print("server-parsed role   :", json_string(seg, "role"))
print("server-parsed content:", json_string(seg, "content"))
print("actual user text     :", obj["messages"][-1]["content"])
