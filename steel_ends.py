"""Refine I-section ends from measured web and flange support, in local metres."""
import numpy as np


def extension(local, size, sign, limit):
    width, depth, length = size
    x, y, z = local.T
    along = z*sign-length/2
    web = (abs(x) < .012) & (abs(y) < depth/2-.02)
    wing = (abs(x) > .025) & (abs(x) <= width/2+.005)
    faces = [(web, x, y, depth), (wing, y+depth/2, x, width), (wing, y-depth/2, x, width)]
    support = []
    for mask, error, across, span in faces:
        valid = mask & (abs(error) < .012) & (along > 0) & (along <= limit)
        support.append((along[valid], abs(error[valid]), across[valid], span))
    # Each new 6 cm interval must be observed on all three faces. Stop at
    # the last supported sample, not the far edge of the interval.
    tail = 0.
    for start in np.arange(0., limit, .06):
        ends = []
        for t, error, across, span in support:
            inside = (t > start) & (t <= start+.06)
            if inside.sum() < 4 or np.ptp(across[inside]) < span*.16 or np.median(error[inside]) > .007:
                break
            values = np.sort(t[inside])
            if values[0]-tail > .035 or np.max(np.diff(values)) > .035:
                break
            ends.append(values[-2])
        if len(ends) != 3:
            break
        tail = min(ends)
    return float(tail) if tail >= .02 else 0.


def refine_steel(objects, points):
    steel = [o for o in objects if o.get("profile") == "I"]
    # Partition free space between existing collinear fragments. Never grow
    # into a neighbouring member or inflate the extent by processing twice.
    updates = []
    for member in steel:
        if "endCheck" in member:
            continue
        center, basis, size = (np.asarray(member[k]) for k in ("center","basis","size"))
        half = size[2]/2
        limits = np.array([1.2, 1.2])
        for other in steel:
            if other is member or abs(basis[:,2] @ other["axis"]) < .999:
                continue
            delta = (other["center"]-center) @ basis
            if np.linalg.norm(delta[:2]) > .08:
                continue
            index = int(delta[2] > 0)
            gap = abs(delta[2])-half-other["length"]/2
            limits[index] = min(limits[index], max(0., gap/2))
        bounds = abs(basis) @ (size/2+[.03,.03,max(limits)])
        keep = np.ones(len(points), bool)
        for k in range(3):
            keep &= abs(points[:,k]-center[k]) <= bounds[k]
        local = (points[keep]-center) @ basis
        delta = [extension(local, size, sign, limit) for sign, limit in zip((-1,1), limits)]
        updates.append((member, delta))

    for item, delta in updates:
        before = dict(center=np.asarray(item["center"]).copy(), length=float(item["length"]))
        item["center"] = before["center"] + np.asarray(item["axis"])*(delta[1]-delta[0])/2
        item["length"] = before["length"]+sum(delta)
        item["size"] = np.r_[item["size"][:2], item["length"]]
        item["endCheck"] = dict(original=before, added=delta)
        if sum(delta):
            item.pop("scanCheck", None)

    # Report geometric proximity to a beam's lower flange only; this does not
    # identify welds, fasteners, load paths or structural capacity.
    for column in (o for o in steel if o["type"]=="column"):
        column.pop("beamContacts", None)
        top = np.asarray(column["center"]) + np.asarray(column["axis"])*column["length"]/2
        for beam in (o for o in steel if o["type"]=="beam"):
            frame = np.asarray(beam["basis"])
            if abs(frame[:,1] @ column["axis"]) < .999:
                continue
            x, y, z = abs((top-beam["center"]) @ frame)
            width, depth, length = np.asarray(beam["size"])/2
            separation = y-depth
            if (top-beam["center"]) @ column["axis"] >= 0 or abs(separation) > .02:
                continue
            if x > min(.04,width/2) or z > length+.015:
                continue
            column.setdefault("beamContacts", []).append(dict(id=beam["id"], gap=float(separation)))
