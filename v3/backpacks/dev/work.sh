pip install -q numpy
cd v3/backpacks
python make_test.py
# The program that asks, with a false model that always gives the reference.
python - <<'P' &
import json, http.server
from lab import *
items={i["question"]:i for i in map(json.loads,open("test.jsonl"))}
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def do_POST(self):
        b=json.loads(self.rfile.read(int(self.headers["Content-Length"]))); i=items[b["messages"][1]["content"]]
        t=tagged(i["commands"]) if len(b["messages"])<=2 or "before" in i else "not decided"
        d=json.dumps({"choices":[{"message":{"content":t}}]}).encode()
        self.send_response(200); self.send_header("Content-Length",str(len(d))); self.end_headers(); self.wfile.write(d)
http.server.ThreadingHTTPServer(("",8080),H).serve_forever()
P
sleep 2
python evaluate.py --url http://localhost:8080/v1 --model fake --parallel 3 --out /tmp/fake.jsonl 2>&1 | tr '\r' '\n' | tail -40
kill %1
python - <<'P'
import json
from lab import *
items=[json.loads(l) for l in open("test.jsonl")]
r=packs_for(items); a=ask(request(i,p) for i,(p,_) in zip(items,r))
print("system chars", sorted(len(x["system"]) for x in a)[::16])
P
