"""
Generate synthetic geometry problems for probing.

Each problem records:
  prompt          - the question text given to the model
  notation        - how the problem is worded (see Notations below)
  answer          - the value the question asks for
  prompt_numbers  - the numbers stated in the prompt, in a fixed order (used for baselines)
  targets         - hidden quantities to probe for. Most are NOT written in the prompt,
                    so a probe that recovers them means the model computed them internally.
  target_types    - "reg" (continuous) or "clf" (binary)
  points, slots   - what the template was filled with (render() rebuilds the prompt from them)
  spans           - [start, end) character span in the prompt of each field's first mention:
                    slots (r, a, ...), points (p1, ...) and their coordinates (p1.x, p1.y, ...)

Families:
  midpoint       linear control: midpoint coordinates are linear in the stated numbers
  distance       distance between two points (sqrt of a sum of squares)
  triangle_area  area / orientation / perimeter of a triangle from its vertices
  circle_inside  whether a point lies inside a circle (needs a distance, then a comparison)
  rect_diagonal  two-step problem: width + diagonal -> height (never asked) -> area
                 (only ~1000 unique prompts exist with diagonals <= 200)

Notations: one drawn problem can be worded several ways. Every wording keeps the same
prompt_numbers, targets and answer, so all wordings of a problem share a train/test group.
  cartesian    points as (3, -4). The canonical wording: its rows never depend on which other
               notations are requested, and its ids carry no suffix.
  complex      points as complex numbers 3 - 4i "in the complex plane" (geometry words kept)
  complex_alg  bare complex-number algebra, no geometry words: "Compute |z - w|"
               (no triangle_area: an algebraic area question would have to state the formula)
  rect_diagonal has no coordinates, so it is cartesian only.

Usage:
  python make_dataset.py --n_per_family 1500 --out data/geometry.jsonl
  python make_dataset.py --n_per_family 1500 --families midpoint distance triangle_area circle_inside \
      --notations cartesian complex complex_alg --out data/geometry_notations.jsonl
"""
import argparse
import json
import math
import random
import string

FINAL = "Put your final answer in \\boxed{}."

LETTERS = ["A", "B", "C", "P", "Q", "R", "M", "N"]

NOTATIONS = ("cartesian", "complex", "complex_alg")

# TEMPLATES[family][notation]: format strings over {a} {b} {c} (point names), {p1} {p2} {p3}
# (points, rendered per notation by point_parts) and scalar slots ({r}, {w}, {d}).
# render() appends " " + FINAL to every template.
TEMPLATES = dict(
    midpoint=dict(
        cartesian=[
            "Point {a} is at {p1} and point {b} is at {p2}. "
            "What is the x-coordinate of the midpoint of segment {a}{b}?",
            "In the coordinate plane, {a} = {p1} and {b} = {p2}. "
            "Find the x-coordinate of the midpoint of {a}{b}.",
        ],
        complex=[
            "In the complex plane, point {a} is {p1} and point {b} is {p2}. "
            "What is the real part of the midpoint of segment {a}{b}?",
            "The points {a} = {p1} and {b} = {p2} lie in the complex plane. "
            "Find the real part of the midpoint of {a}{b}.",
        ],
        complex_alg=[
            "Let z = {p1} and w = {p2}. What is the real part of (z + w)/2?",
            "Find the real part of the average of the complex numbers {p1} and {p2}.",
        ],
    ),
    distance=dict(
        cartesian=[
            "Point {a} is at {p1} and point {b} is at {p2}. "
            "What is the distance between {a} and {b}? Round to two decimal places.",
            "Find the length of segment {a}{b}, where {a} = {p1} and {b} = {p2}. "
            "Round to two decimal places.",
            "How far apart are the points {p1} and {p2}? Round to two decimal places.",
        ],
        complex=[
            "In the complex plane, point {a} is {p1} and point {b} is {p2}. "
            "What is the distance between {a} and {b}? Round to two decimal places.",
            "Find the length of segment {a}{b} in the complex plane, where {a} = {p1} and {b} = {p2}. "
            "Round to two decimal places.",
            "How far apart are the points {p1} and {p2} in the complex plane? "
            "Round to two decimal places.",
        ],
        complex_alg=[
            "Let z = {p1} and w = {p2}. Compute |z - w|. Round to two decimal places.",
            "What is the modulus of ({p1}) - ({p2})? Round to two decimal places.",
            "Find |z - w| for z = {p1} and w = {p2}. Round to two decimal places.",
        ],
    ),
    triangle_area=dict(
        cartesian=[
            "Triangle {a}{b}{c} has vertices {a} = {p1}, {b} = {p2}, and {c} = {p3}. "
            "What is the area of the triangle?",
            "Find the area of the triangle with vertices {p1}, {p2}, and {p3}.",
        ],
        complex=[
            "Triangle {a}{b}{c} in the complex plane has vertices {a} = {p1}, {b} = {p2}, and {c} = {p3}. "
            "What is the area of the triangle?",
            "Find the area of the triangle in the complex plane with vertices {p1}, {p2}, and {p3}.",
        ],
    ),
    circle_inside=dict(  # p1 = center, p2 = the point
        cartesian=[
            "A circle has center {p1} and radius {r}. Is the point {p2} inside the circle? "
            "Answer yes or no.",
            "Consider the circle centered at {p1} with radius {r}. Does the point {p2} lie "
            "strictly inside it? Answer yes or no.",
        ],
        complex=[
            "In the complex plane, a circle has center {p1} and radius {r}. "
            "Is the point {p2} inside the circle? Answer yes or no.",
            "Consider the circle in the complex plane centered at {p1} with radius {r}. "
            "Does the point {p2} lie strictly inside it? Answer yes or no.",
        ],
        complex_alg=[
            "Let z = {p2} and c = {p1}. Is |z - c| < {r}? Answer yes or no.",
            "Is the modulus of ({p2}) - ({p1}) less than {r}? Answer yes or no.",
        ],
    ),
    rect_diagonal=dict(
        cartesian=[
            "A rectangle has width {w} and a diagonal of length {d}. What is the area of the rectangle?",
            "The diagonal of a rectangle is {d} and one of its sides is {w}. Find the area of the rectangle.",
            "A rectangle with a side of length {w} has diagonals of length {d}. Compute its area.",
            "In rectangle ABCD, AB = {w} and the diagonal AC = {d}. What is the area of ABCD?",
        ],
    ),
)


def point_parts(p, notation):
    """A point as text pieces, each tagged with the coordinate it writes ("x", "y") or None.
    cartesian: (3, -4). Otherwise x + yi written the way a math text would: 3 - 4i, 5i, -i, 7, 3 + i."""
    x, y = p
    if notation == "cartesian":
        return [("(", None), (str(x), "x"), (", ", None), (str(y), "y"), (")", None)]
    if y == 0:
        return [(str(x), "x")]
    im = "i" if abs(y) == 1 else f"{abs(y)}i"
    if x == 0:
        return [(im if y > 0 else f"-{im}", "y")]
    return [(str(x), "x"), (f" {'+' if y > 0 else '-'} ", None), (im, "y")]


def render(family, notation, template, points, slots):
    """The problem text, and the [start, end) character span of each template field's first
    mention: slots (r, a, ...), points (p1, p2, ...) and their coordinates (p1.x, p1.y, ...)."""
    text, spans = "", {}
    for literal, field, _, _ in string.Formatter().parse(TEMPLATES[family][notation][template]):
        text += literal
        if field is None:
            continue
        start = len(text)
        if field in slots:
            text += str(slots[field])
        else:  # p1, p2, ...
            for piece, coord in point_parts(points[int(field[1:]) - 1], notation):
                if coord:
                    spans.setdefault(f"{field}.{coord}", [len(text), len(text) + len(piece)])
                text += piece
        spans.setdefault(field, [start, len(text)])
    return text + " " + FINAL, spans


def pick_names(rng, k):
    return rng.sample(LETTERS, k)


def rnd_pt(rng, lo=-20, hi=20):
    return rng.randint(lo, hi), rng.randint(lo, hi)


def n_templates(family):
    return len(TEMPLATES[family]["cartesian"])


# ---------------------------------------------------------------- families
# Each draws one problem from `rng`, including the index of its cartesian template.
# The draw order is part of the dataset: changing it changes every problem after it.

def midpoint(rng):
    (x1, y1), (x2, y2) = rnd_pt(rng), rnd_pt(rng)
    a, b = pick_names(rng, 2)
    t = rng.randrange(n_templates("midpoint"))
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    return dict(
        points=[(x1, y1), (x2, y2)], slots=dict(a=a, b=b), template=t,
        answer=mx, answer_type="float", asked_target="mid_x",
        prompt_numbers=[x1, y1, x2, y2],
        targets=dict(mid_x=mx, mid_y=my, dx=x2 - x1),
        target_types=dict(mid_x="reg", mid_y="reg", dx="reg"),
    )


def distance(rng):
    (x1, y1), (x2, y2) = rnd_pt(rng), rnd_pt(rng)
    while (x1, y1) == (x2, y2):
        x2, y2 = rnd_pt(rng)
    a, b = pick_names(rng, 2)
    t = rng.randrange(n_templates("distance"))
    dx, dy = abs(x2 - x1), abs(y2 - y1)
    d2 = dx * dx + dy * dy
    d = math.sqrt(d2)
    return dict(
        points=[(x1, y1), (x2, y2)], slots=dict(a=a, b=b), template=t,
        answer=round(d, 2), answer_type="float", asked_target="dist",
        prompt_numbers=[x1, y1, x2, y2],
        targets=dict(dist=d, dist_sq=d2, abs_dx=dx, abs_dy=dy),
        target_types=dict(dist="reg", dist_sq="reg", abs_dx="reg", abs_dy="reg"),
    )


def triangle_area(rng):
    while True:
        p = [rnd_pt(rng, -15, 15) for _ in range(3)]
        (x1, y1), (x2, y2), (x3, y3) = p
        signed = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        if abs(signed) >= 1:
            break
    a, b, c = pick_names(rng, 3)
    t = rng.randrange(n_templates("triangle_area"))
    sides = [math.dist(p[0], p[1]), math.dist(p[1], p[2]), math.dist(p[0], p[2])]
    return dict(
        points=p, slots=dict(a=a, b=b, c=c), template=t,
        answer=abs(signed), answer_type="float", asked_target="area",
        prompt_numbers=[x1, y1, x2, y2, x3, y3],
        targets=dict(area=abs(signed), perimeter=sum(sides), longest_side=max(sides),
                     counterclockwise=int(signed > 0)),
        target_types=dict(area="reg", perimeter="reg", longest_side="reg", counterclockwise="clf"),
    )


def circle_inside(rng):
    want_inside = rng.random() < 0.5  # balance yes/no answers
    while True:
        (h, k), (px, py) = rnd_pt(rng, -15, 15), rnd_pt(rng, -15, 15)
        r = rng.randint(2, 15)
        d = math.dist((h, k), (px, py))
        if abs(d - r) > 0.25 and (d < r) == want_inside:  # skip points (almost) on the circle
            break
    t = rng.randrange(n_templates("circle_inside"))
    inside = int(d < r)
    return dict(
        points=[(h, k), (px, py)], slots=dict(r=r), template=t,
        answer="yes" if inside else "no", answer_type="bool", asked_target="inside",
        prompt_numbers=[h, k, r, px, py],
        targets=dict(inside=inside, dist_to_center=d, margin=d - r),
        target_types=dict(inside="clf", dist_to_center="reg", margin="reg"),
    )


def _pythagorean_triples(cmax=200):
    out = set()
    for m in range(2, 40):
        for n in range(1, m):
            if (m - n) % 2 == 1 and math.gcd(m, n) == 1:
                a, b, c = m * m - n * n, 2 * m * n, m * m + n * n
                k = 1
                while k * c <= cmax:
                    out.add((k * a, k * b, k * c))
                    out.add((k * b, k * a, k * c))
                    k += 1
    return sorted(out)


_TRIPLES = _pythagorean_triples()


def rect_diagonal(rng):
    w, h, d = rng.choice(_TRIPLES)
    t = rng.randrange(n_templates("rect_diagonal"))
    return dict(
        points=[], slots=dict(w=w, d=d), template=t,
        answer=w * h, answer_type="float", asked_target="area",
        prompt_numbers=[w, d],
        targets=dict(height=h, area=w * h, perimeter=2 * (w + h)),
        target_types=dict(height="reg", area="reg", perimeter="reg"),
    )


FAMILIES = dict(midpoint=midpoint, distance=distance, triangle_area=triangle_area,
                circle_inside=circle_inside, rect_diagonal=rect_diagonal)


def rows_for(fam, pid, problem, notations, seed):
    """One output row per requested notation this family has a wording for."""
    points, slots = problem.pop("points"), problem.pop("slots")
    t_cart = problem.pop("template")
    for notation in notations:
        if notation not in TEMPLATES[fam]:
            continue
        if notation == "cartesian":
            rid, t = pid, t_cart
        else:  # own RNG per row, so extra wordings never shift the cartesian stream
            rid = f"{pid}-{notation}"
            t = random.Random(f"{seed}:{pid}:{notation}").randrange(len(TEMPLATES[fam][notation]))
        prompt, spans = render(fam, notation, t, points, slots)
        yield dict(id=rid, family=fam, notation=notation, prompt=prompt, template=t, **problem,
                   points=points, slots=slots, spans=spans)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_per_family", type=int, default=1500)
    ap.add_argument("--families", nargs="*", default=list(FAMILIES))
    ap.add_argument("--notations", nargs="+", choices=NOTATIONS, default=["cartesian"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/geometry.jsonl")
    args = ap.parse_args()

    import os
    from collections import Counter
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rng = random.Random(args.seed)
    n_total = 0
    with open(args.out, "w", newline="\n") as f:  # same bytes on every OS
        for fam in args.families:
            seen, items, tries = set(), [], 0
            # de-duplicate on the cartesian wording so identical problems can't leak across
            # train/test (other wordings of a problem share its numbers, hence its group)
            while len(items) < args.n_per_family and tries < 50 * args.n_per_family:
                tries += 1
                ex = FAMILIES[fam](rng)
                key = render(fam, "cartesian", ex["template"], ex["points"], ex["slots"])[0]
                if key in seen:
                    continue
                seen.add(key)
                items.append(ex)
            if len(items) < args.n_per_family:
                print(f"[warn] {fam}: only {len(items)} unique problems available")
            counts = Counter()
            for i, ex in enumerate(items):
                for row in rows_for(fam, f"{fam}-{i:05d}", ex, args.notations, args.seed):
                    f.write(json.dumps(row) + "\n")
                    counts[row["notation"]] += 1
            n_total += sum(counts.values())
            print(f"{fam:14s} " + "  ".join(f"{n}={c}" for n, c in counts.items()))
    print(f"wrote {n_total} problems to {args.out}")


if __name__ == "__main__":
    main()
