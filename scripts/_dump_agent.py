p = r"C:\Users\6700XT\.pi\agent\install\releases\1.6.0\node_modules\@earendil-works\pi-coding-agent\dist\bundle\chunks\chunk-KSDI5FD4.js"
s = open(p, encoding="utf-8", errors="replace").read()
start = int(__import__("sys").argv[1]) if len(__import__("sys").argv) > 1 else 1850400
end = int(__import__("sys").argv[2]) if len(__import__("sys").argv) > 2 else 1851300
print(s[start:end])
