import json

m = json.load(open('reports/m4_2_model_map.json', encoding='utf-8'))['tensor_map']


def sn(t):
    return int(t['shard'].split('-')[1])


print('file_shard  ngram  other  other_sample')
for fs in range(4, 40):
    rows = [(n, t) for n, t in m.items() if sn(t) == fs]
    ng = [n for n, t in rows if 'ngram_embedding' in n]
    ot = [n for n, t in rows if 'ngram_embedding' not in n]
    sample = ot[0][-52:] if ot else ''
    print('%10d  %5d  %5d  %s' % (fs, len(ng), len(ot), sample))

print()
l1 = {n for n in m if n.startswith('model.language_model.layers.1.')}
l1ng = {n for n in l1 if 'ngram_embedding' in n}
print('layer1 tensors: %d  ngram: %d  other: %d' % (len(l1), len(l1ng), len(l1) - len(l1ng)))
print('layer1 non-PLE shards:', sorted({sn(m[n]) for n in l1 - l1ng}))
print()
# Where exactly does each ngram tensor live, in index order?
idx = {}
for n, t in m.items():
    if 'ngram_embedding' not in n:
        continue
    i = int(n.split('.shard_')[1].split('.')[0])
    idx[i] = sn(t)
order = sorted(idx)
print('ngram[0] -> file %d, ngram[127] -> file %d' % (idx[order[0]], idx[order[-1]]))
print('first 8:', [(i, idx[i]) for i in order[:8]])
print('all in ascending file order?', all(idx[order[i]] <= idx[order[i + 1]] for i in range(len(order) - 1)))
