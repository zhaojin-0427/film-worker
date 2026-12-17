"""Bind the contact pass and its final Blender recheck to the local production."""
import hashlib
import json
import math
from itertools import groupby

VERSION = 2
REVIEW_VERSION = 2
REVIEW_MOVIE = '首版自检对比.mp4'
REPORT = 'contacts.json'
KINDS = ('body', 'support')
MAX_HANDOFF_GAP_M = .03
MAX_REACH_GAP_M = .06
REACH_PARTS = {'shoulder': '肩', 'upper_arm': '上臂', 'forearm': '前臂', 'wrist': '腕'}


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def held_sides(items):
    if isinstance(items, list) and all(isinstance(label, str) for label in items):
        return dict.fromkeys(items, 'both')
    if not isinstance(items, dict) or any(side not in ('L', 'R', 'both') for side in items.values()):
        raise ValueError('held 应为道具名称列表，或按道具名称指定 L、R、both')
    return items


def _prop_links(shot, definitions):
    """Hands reserved by permanent attachments or explicit grips in this shot."""
    support = shot.get('support')
    if support is not None and not isinstance(support, dict):
        raise ValueError('support 必须按本镜头的人物名称分组')
    held, occupied, parents = set(), set(), set()
    for label in shot['tracks']:
        parent = definitions.get(label, {}).get('parent')
        if isinstance(parent, str):
            parents.add(parent.partition(':')[0])
            if parent.endswith((':forearm.L', ':forearm.R')):
                occupied.add((parent.rsplit(':', 1)[0], parent[-1]))
    for owner, settings in (support or {}).items():
        if not isinstance(settings, dict):
            raise ValueError('support 必须按本镜头的人物名称分组')
        items = held_sides(settings.get('held', {}))
        held.update(items)
        for side in items.values():
            occupied.update((owner, s) for s in ('LR' if side == 'both' else side))
    return held, occupied, parents


def handoff_ranges(shot, definitions):
    """A free prop may change hands, with up to two simultaneous contact points."""
    entries = shot.get('handoffs', [])
    if not isinstance(entries, list):
        raise ValueError('handoffs 必须是分时持物数组')
    if not entries:
        return []
    held, occupied, parents = _prop_links(shot, definitions)
    hands, props = set(), {}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {'actor', 'side', 'object', 'start', 'end'}:
            raise ValueError('分时持物须指定 actor、side、object、start、end')
        actor, side, name = entry['actor'], entry['side'], entry['object']
        first, last = entry['start'], entry['end']
        if (not isinstance(actor, str) or not isinstance(name, str) or side not in ('L', 'R')
                or actor not in shot['tracks'] or name not in shot['tracks']
                or definitions.get(actor, {}).get('kind') != 'actor'
                or type(first) is not int or type(last) is not int or not shot['start'] <= first <= last <= shot['end']):
            raise ValueError('分时持物的角色、道具、左右手或镜头内帧段无效')
        spec = definitions.get(name, {})
        size = spec.get('size')
        if (spec.get('kind') not in ('box', 'sphere', 'cylinder', 'cone') or spec.get('parent') or spec.get('parts')
                or name in parents or not isinstance(size, list) or len(size) != 3
                or not all(type(d) in (int, float) and 0 < d <= .4 for d in size)):
            raise ValueError(f'{name} 分时持物需要独立的小型实体道具')
        if name in held or (actor, side) in occupied:
            raise ValueError(f'{name} 不可与 held 或已挂接的道具共用同一只手或物件')
        for n in range(first, last + 1):
            if (n, actor, side) in hands or props.get((n, name), 0) >= 2:
                raise ValueError(f'F{n} 分时持物重叠，每手限一件，每件最多两只手')
            hands.add((n, actor, side))
            props[n, name] = props.get((n, name), 0) + 1
    return entries


def _valid_reach(item, names, first, last):
    a, b = item.get('actor'), item.get('target')
    start, end = item.get('start'), item.get('end')
    return (all(isinstance(k, str) and k in names for k in (a, b)) and a != b
            and all(item.get(k) in ('L', 'R') for k in ('side', 'target_side'))
            and isinstance(item.get('part'), str) and item['part'] in REACH_PARTS
            and type(start) is int and type(end) is int and first <= start <= end <= last)


def reach_ranges(shot, definitions):
    """A free hand can touch a specific part of another actor's arm."""
    entries = shot.get('reaches', [])
    if not isinstance(entries, list):
        raise ValueError('reaches 应为人物接触数组')
    if not entries:
        return []
    actors = {name for name in shot['tracks'] if definitions.get(name, {}).get('kind') == 'actor'}
    _, held, _ = _prop_links(shot, definitions)
    occupied = set()
    for item in entries:
        if (not isinstance(item, dict) or set(item) != {
                'actor', 'side', 'target', 'target_side', 'part', 'start', 'end'}):
            raise ValueError('人物接触须指定 actor、side、target、target_side、part、start、end')
        if not _valid_reach(item, actors, shot['start'], shot['end']):
            raise ValueError('人物接触须在本镜内，指定不同角色、各自左右侧及肩、上臂、前臂或腕')
        start, end = item['start'], item['end']
        hand = item['actor'], item['side']
        if hand in held:
            raise ValueError('人物接触不可与 held 或已挂接的道具共用同一只手')
        if any((h['actor'], h['side']) == hand and max(h['start'], start) <= min(h['end'], end)
               for h in shot.get('handoffs', [])):
            raise ValueError('同一只手不可在同一帧同时交接道具和触碰人物')
        for f in range(start, end + 1):
            if (f, hand) in occupied:
                raise ValueError(f'F{f} 同一只手只可指定一个接触目标')
            occupied.add((f, hand))
    return entries


def _measure_handoffs(scene, entries, actors, field):
    from contact_support import _tip
    from mathutils import Vector

    current, subframe = scene.frame_current, scene.frame_subframe
    try:
        for row in entries:
            arm = actors[row['actor']]['forearm.' + row['side']]
            prop = scene.objects[row['object']]
            tip = Vector(_tip(arm))
            gaps = []
            for n in range(row['start'], row['end'] + 1):
                scene.frame_set(n)
                world = arm.matrix_world @ tip
                hit, point, _, _ = prop.closest_point_on_mesh(prop.matrix_world.inverted() @ world)
                if not hit or arm.hide_render or prop.hide_render:
                    raise ValueError(f'F{n} 无法测量已声明的手臂或道具')
                gaps.append(round((prop.matrix_world @ point - world).length, 7))
            row[field] = gaps
    finally:
        scene.frame_set(current, subframe=subframe)


def _gap_issues(row, peaks, before, after, limit, label, description):
    first, last = row['start'], row['end']
    peaks.update((first, last))
    for field, numbers in (('before_m', before), ('after_m', after)):
        gaps = row.get(field)
        if (not isinstance(gaps, list) or len(gaps) != last - first + 1 or
                not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in gaps)):
            raise ValueError(f'{label}距离复检不完整')
        missed = [n for n, gap in enumerate(gaps, first) if gap > limit]
        numbers.update(missed)
        if field == 'after_m':
            for _, run in groupby(enumerate(missed), lambda item: item[1] - item[0]):
                frames = [n for _, n in run]
                worst = max(frames, key=lambda n: gaps[n - first])
                peaks.add(worst)
                yield dict(start=frames[0], end=frames[-1], issue=(
                    f"{description}，F{worst} 最大间距 {100 * gaps[worst - first]:.2f} cm"))


def _handoff_issues(report, peaks, before, after):
    actors = {row['name']: row for row in report['actors']}
    entries = report.get('handoffs', [])
    if not isinstance(entries, list):
        raise ValueError('分时持物报告格式错误')
    for row in entries:
        if not isinstance(row, dict) or not isinstance(row.get('actor'), str):
            raise ValueError('分时持物报告格式错误')
        actor = actors.get(row['actor'])
        first, last = row.get('start'), row.get('end')
        if (not actor or row.get('object') not in actor.get('objects', {}).values() or row.get('side') not in ('L', 'R')
                or type(first) is not int or type(last) is not int
                or not actor['start'] <= first <= last <= actor['end']):
            raise ValueError('分时持物报告与镜头不符')
        description = f"{row['actor']} {row['side']} 手与 {row['object']} 脱离"
        yield from _gap_issues(row, peaks, before, after, MAX_HANDOFF_GAP_M, '分时持物', description)


def _reach_issues(report, peaks, before, after):
    entries = report.get('reaches', [])
    if not isinstance(entries, list):
        raise ValueError('人物接触报告格式错误')
    if not entries:
        return
    # Blender root names can have numeric suffixes and include the separator.
    # A plan ID from another shot must not substitute for either actual root.
    shots = {a['name']: (a['start'], a['end']) for a in report['actors']}
    occupied = set()
    for row in entries:
        if (not isinstance(row, dict) or not isinstance(row.get('actor'), str) or row['actor'] not in shots
                or not _valid_reach(row, shots, *shots[row['actor']])
                or shots[row['actor']] != shots[row['target']]):
            raise ValueError('人物接触报告与镜头不符')
        for frame in range(row['start'], row['end'] + 1):
            hand = row['actor'], row['side'], frame
            if hand in occupied:
                raise ValueError(f'F{frame} 人物接触报告同手重复')
            occupied.add(hand)
        description = (f"{row['actor']} {row['side']} 手与 {row['target']} {row['target_side']} "
                       f"{REACH_PARTS[row['part']]} 未贴合")
        yield from _gap_issues(row, peaks, before, after, MAX_REACH_GAP_M, '人物接触', description)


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
    unresolved.extend(_handoff_issues(report, peaks, before, after))
    unresolved.extend(_reach_issues(report, peaks, before, after))
    report.update(focus_frames=sorted(peaks), peak_frames=sorted(critical, key=lambda n: -critical[n]), unresolved=unresolved, summary=dict(
        actors=len(report['actors']), corrected_frames=len(corrected), before_frames=len(before),
        after_frames=len(after), severe_ranges=len(unresolved)))
    return report


def solve(scene, plan, cast, joints, cameras, timeline, *, motion=None):
    from contact_solver import audit_actor, repair_actor
    from contact_support import audit_support, capture_support, repair_support

    report = dict(version=VERSION, frames=len(timeline['pts']), source_sha256=timeline.get('source_sha256'),
                  actors=[], verified=False)
    all_actors = {}
    for shot in plan['shots']:
        start, end = shot['start'], shot['end']
        # Shot-local floor discovery depends on evaluated visibility, including
        # when the preceding shot contained scenery but no actors.
        scene.frame_set(start)
        objects = cast[start]
        ranges = handoff_ranges(shot, plan['objects']) if 'handoffs' in shot else []
        reaches = reach_ranges(shot, plan['objects']) if 'reaches' in shot else []
        group, actors, planted = [], {}, {}
        options = dict(objects=objects, support=shot.get('support'))
        if motion and joints[start]:
            motion.frame_cast(scene, shot, objects, joints[start], cameras[start])
            from motion_fit import held_contacts
            persistent = list(held_contacts(shot, plan['objects'], objects)) if shot.get('support') else []
            if persistent:
                from support_handoff import can_fit
                matched = motion.matched_actors(scene, joints[start], cameras[start])
                scene.frame_set(start)
                persistent = [h for h in persistent if h['actor'] in matched and can_fit(h, objects, joints[start])]
                ranges = [*ranges, *persistent]
                shot = dict(shot, handoffs=ranges)
        for name, limbs in joints[start].items():
            parts = dict(limbs, root=objects[name])
            actor = parts['root'].name
            actors[actor] = parts
            all_actors[actor] = parts
            planted[actor] = set()
            reference = capture_support(scene, parts, start, end, **options)
            body = repair_actor(scene, parts, start, end, camera=cameras[start])
            support = repair_support(scene, parts, start, end, reference=reference, planted=planted[actor], **options)
            group.append(dict(name=actor, start=start, end=end,
                objects={key: ob.name for key, ob in objects.items()}, settings=shot.get('support'),
                body=body, support=support))
        report['actors'].extend(group)
        if reaches:
            from support_reach import measure
            targets = [dict(r, actor=objects[r['actor']].name, target=objects[r['target']].name) for r in reaches]
            measure(scene, targets, actors, 'before_m')
            report.setdefault('reaches', []).extend(targets)
        fixed = set()
        if ranges:
            from support_handoff import solve_handoffs
            entries = [dict(row, actor=objects[row['actor']].name, object=objects[row['object']].name) for row in ranges]
            actor_keys = {objects[row['actor']].name: row['actor'] for row in ranges}
            fixed.update(actor_keys)
            _measure_handoffs(scene, entries, actors, 'before_m')
            if motion and motion.framed:
                from support_depth import align_depth
                align_depth(motion, scene, shot, objects, joints[start], cameras[start], planted)
            ranks = motion.grip_ranks(scene, shot, joints[start], cameras[start]) if motion else None
            written = solve_handoffs(scene, shot, objects, joints[start], cameras[start], ranks=ranks)
            _measure_handoffs(scene, entries, actors, 'after_m')
            report.setdefault('handoffs', []).extend(entries)
        # Preserve explicit contacts, then fit only limbs still free to move.
        # Share the existing post-handoff measurement and cross-cast pass.
        fitted = set()
        if motion and joints[start]:
            fitted = motion.fit_free(scene, shot, objects, joints[start], cameras[start], planted)
            if len(group) == 1:
                from support_balance import fit_balance
                from support_body import fit_body
                from support_cartwheel import fit_cartwheel
                from support_stance import fit_stance
                fitted.update(fit_stance(motion, scene, shot, objects, joints[start], cameras[start], planted))
                fitted.update(fit_cartwheel(motion, scene, shot, objects, joints[start], cameras[start], planted))
                fitted.update(fit_balance(motion, scene, shot, objects, joints[start], cameras[start], planted))
                fitted.update(fit_body(motion, scene, shot, objects, joints[start], cameras[start], planted))
        for row in group:
            actor = row['name']
            support = row['support']
            if actor in fixed:
                frames = written.get(actor_keys[actor], [])
                numbers = sorted(set(support['corrected_numbers']).union(frames))
                support.update(handoff_frames=frames, corrected_numbers=numbers, corrected_frames=len(numbers))
            if actor in fixed or actor in fitted:
                row['body']['after'] = audit_actor(scene, actors[actor], start, end)
                support['after'] = audit_support(scene, actors[actor], start, end, **options)
        if len(group) < 2:
            continue
        from contact_cast import between, repair_cast
        before = between(scene, actors, start, end)
        _record_cast(group, before, 'before')
        # Do not change the relative pose of independently keyed followers or
        # solids, including another actor used as an explicit obstacle.
        for row in group:
            links = row['support']['after']
            if links['held'] or links['shoes'] or links['solids']:
                fixed.add(row['name'])
                fixed.update(links['held'])
                fixed.update(links['shoes'].values())
        for settings in (shot.get('support') or {}).values():
            if isinstance(settings, dict) and isinstance(settings.get('solids'), list):
                for item in settings['solids']:
                    key = item.get('object') if isinstance(item, dict) else item
                    if isinstance(key, str) and key in objects:
                        fixed.add(objects[key].name)
        changes = repair_cast(scene, actors, start, end, before, camera=cameras[start], fixed=fixed, planted=planted)
        if motion and not changes and any(h['severe'] for h in before):
            from support_crossing import resolve_crossing
            changes = resolve_crossing(scene, actors, start, end, before, camera=cameras[start],
                                       fixed=fixed, planted=planted, motion=motion)
            for name, change in changes.items():
                motion.changes[name]['crossing'] = change['corrected_numbers']
            if not changes:
                from support_shin import resolve_shins
                changes = resolve_shins(scene, actors, start, end, before, camera=cameras[start],
                                        fixed=fixed, planted=planted, motion=motion)
        touched, extended = {}, set()
        if reaches:
            from support_reach import fit_declared
            if motion:
                from support_pair_clear import clear_pair
                from support_pair_foot import ground_pair
                from support_pair_lift import fit_pair_lift
                from support_pair_stride import fit_pair_stride
                from support_pair_touch import bridge_approach, fit_pair_touch
                from support_tension import fit_tension

                def fit_pair(key, solver):
                    for name, frames in solver(motion, scene, shot, objects, joints[start], planted).items():
                        motion.changes[name][key] = frames
                        extended.add(name)

                # Fix the stance before computing the shoulder's reachable volume.
                fit_pair('pair_clear', clear_pair)
                fit_pair('pair_foot', ground_pair)
            touched = fit_declared(scene, shot, objects, joints[start], motion)
            if motion:
                for name, frames in touched.items():
                    motion.changes[name]['touch'] = frames
                extended.update(motion.finish_reach(scene, shot, objects, joints[start]))
                fit_pair('approach', bridge_approach)
                fit_pair('pair_touch', fit_pair_touch)
                fit_pair('inferred_pull', fit_tension)
                fit_pair('pair_lift', fit_pair_lift)
                fit_pair('pair_stride', fit_pair_stride)
        if motion:
            # Complete the foot transfer after the shin collision pass has
            # tapered out and the final upper-body poses have been sampled.
            from support_balance import fit_balance
            from support_body import fit_body
            from support_cartwheel import fit_cartwheel
            from support_stance import fit_stance
            extended.update(fit_stance(motion, scene, shot, objects, joints[start], cameras[start], planted))
            extended.update(fit_cartwheel(motion, scene, shot, objects, joints[start], cameras[start], planted, fixed))
            extended.update(fit_balance(motion, scene, shot, objects, joints[start], cameras[start], planted, fixed))
            extended.update(fit_body(motion, scene, shot, objects, joints[start], cameras[start], planted, fixed))
            from support_step import bridge_steps
            bridge_steps(scene, group, actors, shot, planted)
            from support_rise_path import bridge_rise, bridge_wrists
            bridge_wrists(motion, scene, shot, objects, joints[start], fixed)
            for name, frames in bridge_rise(motion, scene, shot, objects, joints[start], planted).items():
                motion.changes[name]['rise'] = frames
            if len(joints[start]) > 1:
                from motion_cast_holds import sync_cast
                extended.update(sync_cast(motion, scene, shot, objects, joints[start], cameras[start], planted, fixed))
        for row in group:
            actor = row['name']
            if actor not in changes and actor not in touched and actor not in extended:
                continue
            support = row['support']
            numbers = set(support['corrected_numbers'])
            if actor in changes:
                support['cast'] = changes[actor]
                numbers.update(changes[actor]['corrected_numbers'])
            if actor in touched:
                support['touch_frames'] = touched[actor]
                numbers.update(touched[actor])
            support.update(corrected_numbers=sorted(numbers), corrected_frames=len(numbers))
            row['body']['after'] = audit_actor(scene, actors[actor], start, end)
            support['after'] = audit_support(scene, actors[actor], start, end, **options)
        _record_cast(group, between(scene, actors, start, end) if changes or touched or extended else before, 'after')
        if reaches:
            measure(scene, targets, actors, 'after_m')
    if motion:
        report['motion_fit'] = motion.summary()
    return camera_report(scene, report, all_actors)


def camera_report(scene, report, actors):
    if __package__:
        from .contact_visibility import classify
    else:
        from contact_visibility import classify

    summarize(report)
    report['visibility'] = classify(scene, report, actors)
    return report


def _record_cast(group, hits, phase):
    # A pair belongs to the first actor in shot order. Both segment names carry their owner.
    results = {row['name']: row['support'][phase] for row in group}
    for result in results.values():
        result['contacts'] = [hit for hit in result['contacts'] if not hit.get('between_actors')]
    for hit in hits:
        owner = hit['a'].rsplit(' · ', 1)[0]
        results[owner]['contacts'].append(dict(hit, between_actors=True))
    for result in results.values():
        contacts = result['contacts']
        result.update(collision_frames=len({i['frame'] for i in contacts}),
                      severe_frames=len({i['frame'] for i in contacts if i['severe']}),
                      max_penetration_m=max((i['penetration_m'] for i in contacts), default=0.0))


def include_cast(scene, report, actors):
    for (start, end), rows in groupby(report['actors'], lambda a: (a['start'], a['end'])):
        group = list(rows)
        if len(group) < 2:
            continue
        from contact_cast import between
        _record_cast(group, between(scene, {a['name']: actors[a['name']] for a in group}, start, end), 'after')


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
    if report.get('handoffs'):
        _measure_handoffs(scene, report['handoffs'], actors, 'after_m')
    if report.get('reaches'):
        from support_reach import measure
        measure(scene, report['reaches'], actors, 'after_m')
    report['verified'] = True
    return camera_report(scene, report, actors)


def _review_digest(report, evidence):
    # The delivered scene is rigged after review. Bind the measurements taken
    # from its unbound source to the original review, excluding later file hashes.
    payload = [evidence, report['actors'], report.get('handoffs', []), report.get('visibility')]
    if report.get('reaches'):
        payload.append(report['reaches'])
    return hashlib.sha256(json.dumps(payload, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def attach_review(report, path):
    """Tie a residual measurement to the review of this exact, unprepared scene."""
    if not report['unresolved']:
        return
    movie = path.parent / REVIEW_MOVIE
    evidence = json.loads((path.parent / '.author-review.json').read_bytes())
    expected = dict(review_version=REVIEW_VERSION, verdict='pass', frame_count=report['frames'],
                    source=report['source_sha256'], scene=report['compiled'], contacts=checksum(path),
                    record=checksum(path.parent / '制作记录.md'), movie=checksum(movie))
    if not isinstance(evidence, dict) or any(evidence.get(k) != v for k, v in expected.items()):
        raise ValueError('残余接触未对应当前工程的全片自检记录')
    report['visual_review'] = dict(expected, measured=_review_digest(report, expected))


def _reviewed(report, record):
    evidence = report.get('visual_review')
    if report['version'] != VERSION or not isinstance(evidence, dict) or record is None or not record.is_file():
        return False
    expected = dict(review_version=REVIEW_VERSION, verdict='pass', frame_count=report['frames'],
                    source=report['source_sha256'], scene=report.get('compiled'), record=checksum(record))
    expected.update(contacts=evidence.get('contacts'), movie=evidence.get('movie'))
    return (record.stat().st_size > 0 and all(isinstance(expected[k], str) and len(expected[k]) == 64
            for k in ('contacts', 'movie', 'scene'))
            and evidence == dict(expected, measured=_review_digest(report, expected)))


def check(report, count, source, *, scene=None, actors=None, record=None):
    if (report.get('version') not in (1, VERSION) or report.get('frames') != count or report.get('verified') is not True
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
            rows = result['contacts']
            if (result['frames'] != end - start + 1
                    or result['severe_frames'] != len({c['frame'] for c in rows if c['severe']})
                    or not math.isfinite(result['max_penetration_m']) or result['max_penetration_m'] < 0
                    or any(type(c['severe']) is not bool or not start <= c['frame'] <= end
                           or not math.isfinite(c['penetration_m']) or c['penetration_m'] < 0 for c in rows)):
                raise ValueError(f"{actor['name']} 接触复检不完整")
    summarized = summarize(dict(report))
    if report.get('unresolved') != summarized['unresolved'] or report.get('summary') != summarized['summary']:
        raise ValueError('接触检测未通过或汇总不符')
    if summarized['unresolved'] and not _reviewed(report, record):
        raise ValueError('接触检测未通过，穿模或脱手风险缺少匹配的全片自检记录')
    return report['summary']


def delivery_contacts(folder, index, entries, rig):
    if index.get('schema_version') in (1, 2) and 'contact_version' not in index:
        return None  # Historical packages predate the contact pass.
    path = 'meta/' + REPORT
    if index.get('contact_version') not in (1, VERSION) or path not in entries:
        raise ValueError('交付包缺少接触检测报告')
    report = json.loads((folder / path).read_bytes())
    if report.get('version') != index['contact_version'] or report.get('rigged') != checksum(folder / 'model_3d/scene.blend'):
        raise ValueError('接触报告未对应交付工程')
    if report.get('unresolved') and 'meta/制作记录.md' not in entries:
        raise ValueError('接触报告缺少对应的制作记录')
    return check(report, index['frame_count'], index['source_sha256'], actors=[a['name'] for a in rig['actors']],
                 record=folder / 'meta/制作记录.md')
