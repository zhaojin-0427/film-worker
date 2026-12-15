"""Bind the contact pass and its final Blender recheck to the local production."""
import hashlib
import json
import math
from itertools import groupby

VERSION = 1
REPORT = 'contacts.json'
KINDS = ('body', 'support')


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def summarize(report):
    """Count distinct frames, not contact pairs. Prioritize each continuous peak for visual review."""
    peaks, unresolved, critical = set(), [], {}
    corrected, before, after = set(), set(), set()
    for actor in report['actors']:
        for kind in KINDS:
            repair = actor[kind]
            corrected.update(repair['corrected_numbers'])
            for frame in repair.get('grip_ik_frames', []):
                peaks.add(frame)
            for key, numbers in (('before', before), ('after', after)):
                contacts = repair[key]['contacts']
                numbers.update(c['frame'] for c in contacts)
                values = sorted(contacts, key=lambda c: (c['a'], c['b'], c['frame']))
                for pair, rows in groupby(values, lambda c: (c['a'], c['b'])):
                    for _, run in groupby(enumerate(rows), lambda item: item[1]['frame'] - item[0]):
                        hits = [r for i, r in run]
                        worst = max(hits, key=lambda row: row['penetration_m'])
                        peaks.add(worst['frame'])
                        if worst['severe']:
                            critical[worst['frame']] = max(critical.get(worst['frame'], 0), worst['penetration_m'])
                        if key == 'after' and any(row['severe'] for row in hits):
                            issue = (f"{actor['name']} 的 {pair[0]} 与 {pair[1]} 仍相交，"
                                     f"F{worst['frame']} 最大深度 {100 * worst['penetration_m']:.2f} cm")
                            unresolved.append(dict(start=hits[0]['frame'], end=hits[-1]['frame'], issue=issue))
    report.update(focus_frames=sorted(peaks), peak_frames=sorted(critical, key=lambda n: -critical[n]), unresolved=unresolved, summary=dict(
        actors=len(report['actors']), corrected_frames=len(corrected), before_frames=len(before),
        after_frames=len(after), severe_ranges=len(unresolved)))
    return report


def solve(scene, plan, cast, joints, cameras, timeline):
    from contact_solver import repair_actor
    from contact_support import capture_support, repair_support

    report = dict(version=VERSION, frames=len(timeline['pts']), source_sha256=timeline.get('source_sha256'),
                  actors=[], verified=False)
    for shot in plan['shots']:
        start, end = shot['start'], shot['end']
        objects = cast[start]
        for name, limbs in joints[start].items():
            parts = dict(limbs, root=objects[name])
            options = dict(objects=objects, support=shot.get('support'))
            reference = capture_support(scene, parts, start, end, **options)
            body = repair_actor(scene, parts, start, end, camera=cameras[start])
            support = repair_support(scene, parts, start, end, reference=reference, **options)
            report['actors'].append(dict(name=parts['root'].name, start=start, end=end,
                objects={key: ob.name for key, ob in objects.items()}, settings=shot.get('support'),
                body=body, support=support))
    include_cast(scene, report, {cast[start][key].name: dict(limbs, root=cast[start][key])
                                  for start, group in joints.items() for key, limbs in group.items()})
    return summarize(report)


def include_cast(scene, report, actors):
    for (start, end), rows in groupby(report['actors'], lambda a: (a['start'], a['end'])):
        group = list(rows)
        if len(group) < 2:
            continue
        from contact_cast import between
        # A pair belongs to the first actor in shot order. Both segment names carry their owner.
        for row in group:
            after = row['support']['after']
            after['contacts'] = [hit for hit in after['contacts'] if not hit.get('between_actors')]
        for hit in between(scene, {a['name']: actors[a['name']] for a in group}, start, end):
            owner = next(a for a in group if a['name'] == hit['a'].rsplit(' · ', 1)[0])
            after = owner['support']['after']
            after['contacts'].append(dict(hit, between_actors=True))
        for row in group:
            after = row['support']['after']
            hits = after['contacts']
            after.update(collision_frames=len({i['frame'] for i in hits}),
                         severe_frames=len({i['frame'] for i in hits if i['severe']}),
                         max_penetration_m=max((i['penetration_m'] for i in hits), default=0.0))


def recheck(scene, path, project, timeline):
    """Measure the saved scene again after all actors and attachments have been updated."""
    from contact_solver import audit_actor
    from contact_support import audit_support
    from rig_delivery import find_actors

    report = json.loads(path.read_bytes())
    if (report.get('compiled') != checksum(project) or report.get('version') != VERSION or
            report.get('source_sha256') != timeline['source_sha256'] or report.get('frames') != len(timeline['pts'])):
        raise ValueError('接触检测报告与工程或原片不符')
    actors = find_actors(scene)
    if sorted(actors) != sorted(a['name'] for a in report['actors']):
        raise ValueError('接触检测未覆盖全部 L3 角色')
    for row in report['actors']:
        parts, start, end = actors[row['name']], row['start'], row['end']
        objects = {k: scene.objects[v] for k, v in row['objects'].items()}
        row['body']['after'] = audit_actor(scene, parts, start, end)
        row['support']['after'] = audit_support(scene, parts, start, end, objects=objects, support=row['settings'])
    include_cast(scene, report, actors)
    report['verified'] = True
    return summarize(report)


def check(report, count, source, *, scene=None, actors=None):
    if (report.get('version') != VERSION or report.get('frames') != count or report.get('verified') is not True
            or report.get('source_sha256') != source or not isinstance(report.get('actors'), list)
            or (scene is not None and report.get('prepared') != checksum(scene))):
        raise ValueError('缺少与当前工程匹配的接触复检记录')
    names = [actor['name'] for actor in report['actors']]
    if len(set(names)) != len(names) or (actors is not None and sorted(names) != sorted(actors)):
        raise ValueError('接触检测与交付骨架中的人物不一致')
    for actor in report['actors']:
        start, end = actor['start'], actor['end']
        if not 1 <= start <= end <= count:
            raise ValueError('接触检测帧段无效')
        for key in KINDS:
            result = actor[key]['after']
            if (result['frames'] != end - start + 1 or result['severe_frames'] != 0
                    or not math.isfinite(result['max_penetration_m']) or result['max_penetration_m'] < 0
                    or any(c['severe'] or not start <= c['frame'] <= end or not math.isfinite(c['penetration_m'])
                           for c in result['contacts'])):
                raise ValueError(f"{actor['name']} 仍有严重穿模或接触复检不完整")
    if report.get('unresolved') != [] or report.get('summary') != summarize(dict(report))['summary']:
        raise ValueError('接触检测未通过或汇总不符')
    return report['summary']


def delivery_contacts(folder, index, entries, rig):
    if index.get('schema_version') in (1, 2) and 'contact_version' not in index:
        return None  # Historical packages predate the contact pass.
    path = 'meta/' + REPORT
    if index.get('contact_version') != VERSION or path not in entries:
        raise ValueError('交付包缺少接触检测报告')
    report = json.loads((folder / path).read_bytes())
    if report.get('rigged') != checksum(folder / 'model_3d/scene.blend'):
        raise ValueError('接触报告未对应交付工程')
    return check(report, index['frame_count'], index['source_sha256'], actors=[a['name'] for a in rig['actors']])
