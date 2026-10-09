import json,sys
from score import score
rows=json.load(sys.stdin)
print(json.dumps([score(x['text'],x['label']) for x in rows]))
