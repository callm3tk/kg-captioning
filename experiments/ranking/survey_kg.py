"""Full normalized KG survey. No captions, annotations from other datasets or model calls."""
from array import array
from collections import Counter
from itertools import combinations
import json
import math
from kg_captioning.graph.kg_ranking import ROOT, GRAPH, dimensions, features

KEYS = ('area','center','graph_score','predicate_diversity')
OUT = ROOT / 'reports/k1'


def quantiles(values):
    a = sorted(values)
    if not a:
        return {}
    return dict(n=len(a), mean=math.fsum(a)/len(a), zeros=a.count(0), ones=a.count(1),
                **{f'p{p}':a[round((len(a)-1)*p/100)] for p in [0,5,25,50,75,95,99,100]})


def pearson(x,y):
    n = len(x)
    sx,sy = math.fsum(x),math.fsum(y)
    top = n*math.sumprod(x,y)-sx*sy if hasattr(math,'sumprod') else n*math.fsum(a*b for a,b in zip(x,y))-sx*sy
    den = max(0,n*math.fsum(a*a for a in x)-sx*sx)*max(0,n*math.fsum(b*b for b in y)-sy*sy)
    return top/math.sqrt(den) if den else None


def survey():
    sizes = dimensions()
    counts, preds, attrs, boxes, ties = (Counter() for _ in range(5))
    columns = {k:array('d') for k in KEYS}
    means = {k:array('d') for k in KEYS}
    complete = {k:array('d') for k in KEYS}
    with GRAPH.open('rb') as stream:
        for line in stream:
            g = json.loads(line)
            rows = features(g, sizes[g['image_id']])
            counts['images'] += 1
            counts['objects'] += len(rows)
            counts['edges'] += len(g['relationships'])
            counts['no_edges'] += not g['relationships']
            counts['empty'] += not rows
            counts['single'] += len(rows)==1
            counts['multiple_outgoing'] += any(f['out_degree']>=2 for f in rows.values())
            counts['two_step_path'] += any(f['out_degree'] and f['in_degree'] for f in rows.values())
            for edge in g['relationships']:
                preds[edge['predicate']] += 1
                counts['self_loops'] += edge['subject_id']==edge['object_id']
            for obj in g['objects']:
                attrs.update(obj['attributes'])
                counts['attributed'] += bool(obj['attributes'])
            for f in rows.values():
                boxes[f['box_issue'] or 'valid'] += 1
                counts['isolated'] += f['distinct_neighbors']==0
                if not f['box_issue']:
                    for k in KEYS:
                        complete[k].append(f[k])
            for k in KEYS:
                vals = [f[k] for f in rows.values() if f[k] is not None]
                if vals:
                    columns[k].extend(vals)
                    means[k].append(sum(vals)/len(vals))
                    ties[k] += vals.count(max(vals)) > 1
    report = dict(counts=counts, boxes=boxes, top_ties=ties, predicates=preds.most_common(60),
                  attributes=attrs.most_common(60), object_stats={k:quantiles(v) for k,v in columns.items()},
                  image_mean_stats={k:quantiles(v) for k,v in means.items()},
                  complete_objects=len(complete['area']),
                  pearson={a+' / '+b:pearson(complete[a],complete[b]) for a,b in combinations(KEYS,2)})
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'survey.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(counts,boxes)


if __name__=='__main__':
    survey()
