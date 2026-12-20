"""Audit metadata and VG boxes. Only unique COCO IDs enter the caption join."""
from collections import Counter, defaultdict
import json
import math
import re
from experiments.dataset.prepare_alignment import VG, GRAPH, CAPS, OUT, REPORT, save, verify_inputs


def emit(f, **row):
    print(json.dumps(row,ensure_ascii=False,separators=(',',':')),file=f)


def box(coords, size, xywh=False):
    if not isinstance(coords,(list,tuple)) or len(coords)!=4 or not all(
            type(n) in (int,float) and math.isfinite(n) for n in coords):
        return 'invalid', None
    x,y,r,b=coords
    if xywh:
        r,b=x+r,y+b
    w,h=size
    if r<=x or b<=y or min(w,h)<=0:
        return 'degenerate', None
    if x<0 or y<0 or r>w or b>h:
        return 'outside', None
    return 'valid', [x/w,y/h,r/w,b/h]


def geometry(v,c):
    if min(*v,*c)<=0:
        return 'invalid_dimensions'
    if v==c:
        return 'same_size'
    a,b=v[0]/v[1],c[0]/c[1]
    if max(a/b,b/a)<=1.01:
        return 'resize_candidate'
    if max(a*b,1/(a*b))<=1.01:
        return 'possible_rotation'
    return 'aspect_mismatch'


def coco():
    images, caps, ids = {}, defaultdict(list), set()
    stats={}
    for p in CAPS:
        data=json.loads(p.read_bytes())
        split=p.stem.split('_')[1]
        for r in data['images']:
            k=r['id']
            if k in images or min(r['width'],r['height'])<=0:
                raise ValueError(('duplicate/invalid COCO image',k))
            images[k]=(split,r['width'],r['height'],r['flickr_url'])
        for a in data['annotations']:
            k=a['image_id']
            if images[k][0]!=split or a['id'] in ids or not isinstance(a['caption'],str):
                raise ValueError(('duplicate/invalid annotation',a['id']))
            ids.add(a['id'])
            caps[k].append((a['id'],a['caption']))
        stats[split]=dict(images=len(data['images']), captions=len(data['annotations']),
                          version=data['info'],image_fields=list(r),caption_fields=list(a))
    stats.update(images=len(images),captions=len(ids), duplicate_ids=0,
                 duplicate_text_excess_within_image=sum(len(v)-len(set(t for _,t in v)) for v in caps.values()),
                 captions_per_image=Counter(len(caps[k]) for k in images))
    save(REPORT/'coco_statistics.json',stats)
    return images,caps


def run():
    verify_inputs()
    OUT.mkdir(exist_ok=True,parents=True)
    images,caps=coco()
    meta={r['image_id']:r for r in json.loads(VG.read_bytes())}
    groups=defaultdict(list)
    for vid,r in meta.items():
        if r['coco_id'] is not None:
            groups[r['coco_id']].append(vid)
    counts,geo,boxes=Counter(),Counter(),Counter()
    matched={}
    with (OUT/'duplicate_groups.jsonl').open('w') as dup:
        for cid,vs in groups.items():
            if len(vs)>1:
                emit(dup,coco_id=cid,vg_ids=vs,in_coco=cid in images)
    with GRAPH.open('rb') as src, (OUT/'matched_images.jsonl').open('w') as good, (
            OUT/'unresolved_images.jsonl').open('w') as bad, (OUT/'vg_box_issues.jsonl').open('w') as issues:
        for line in src:
            g=json.loads(line)
            vid=g['image_id']
            v=meta.pop(vid)
            cid=v['coco_id']
            row=dict(vg_image_id=vid,coco_id=cid,vg_size=[v['width'],v['height']])
            if cid is None:
                reason='no_coco_id'
            elif len(groups[cid])>1:
                reason='duplicate_group'
            elif cid not in images:
                reason='id_not_in_trainval'
            else:
                split,w,h,url=images[cid]
                geom=geometry(row['vg_size'],[w,h])
                geo[geom]+=1
                flickr=re.search(r'/(\d+)_',url)
                identity=('unknown' if not flickr or not v.get('flickr_id') else
                          'same' if int(flickr[1])==v['flickr_id'] else 'conflict')
                row.update(coco_split=split,coco_size=[w,h],geometry=geom,flickr=identity,
                           caption_count=len(caps[cid]),object_count=len(g['objects']))
                for obj in g['objects']:
                    b=obj['bbox']
                    status,_=box([b[t] for t in 'xywh'] if b else None,row['vg_size'],True)
                    boxes[status]+=1
                    if status!='valid':
                        emit(issues,vg_image_id=vid,object_id=obj['object_id'],reason=status)
                row['spatial_status']=('candidate' if geom in ('same_size','resize_candidate')
                                       and identity=='same' else 'unknown')
                counts['flickr_'+identity]+=1
                counts['spatial_'+row['spatial_status']]+=1
                matched[cid]=vid
                emit(good,**row)
                continue
            counts[reason]+=1
            emit(bad,**row,reason=reason)
    if meta:
        raise ValueError('VG metadata missing graphs')
    save(REPORT/'matching_statistics.json',dict(counts=counts,geometry=geo,vg_boxes=boxes,
        unique_vg_ids_in_coco=len(groups.keys() & images.keys()),singleton_matches=len(matched),
        coco_without_vg=len(images.keys()-groups.keys()),reference_captions=sum(len(caps[k]) for k in matched)))
    print(counts,geo,boxes)


if __name__=='__main__':
    run()
