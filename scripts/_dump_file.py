import sys

p = sys.argv[1]
s = open(p, encoding="utf-8", errors="replace").read()
start = int(sys.argv[2])
end = int(sys.argv[3])
print(s[start:end])
