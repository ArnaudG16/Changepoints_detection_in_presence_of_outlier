"""Fonctions quadratiques par morceaux de theta, utilisées par R-FPOP.

Une fonction est une liste de morceaux triés de gauche à droite. Sur [a, b],
elle vaut q(theta) = A theta^2 + B theta + C, et tau est la dernière rupture
associée à ce morceau.
"""
import math
from dataclasses import dataclass


@dataclass
class Piece:
    a: float
    b: float
    A: float
    B: float
    C: float
    tau: int

    def value(self, theta):
        return (self.A * theta + self.B) * theta + self.C

    def minimum(self):
        """(valeur minimale, argmin) de q sur [a, b]."""
        candidates = [self.a, self.b]
        if self.A > 0:
            vertex = -self.B / (2.0 * self.A)
            if self.a < vertex < self.b:
                candidates.append(vertex)
        best = min(candidates, key=self.value)
        return self.value(best), best


def split(piece, points):
    """Coupe un morceau aux points donnés (triés, strictement intérieurs)."""
    bounds = [piece.a] + list(points) + [piece.b]
    return [Piece(u, v, piece.A, piece.B, piece.C, piece.tau)
            for u, v in zip(bounds[:-1], bounds[1:])]


def merge(pieces):
    """Fusionne les morceaux voisins identiques (même quadratique, même tau)."""
    out = [pieces[0]]
    for p in pieces[1:]:
        last = out[-1]
        if (p.A, p.B, p.C, p.tau) == (last.A, last.B, last.C, last.tau):
            last.b = p.b
        else:
            out.append(p)
    return out


def crossings(piece, c):
    """Points de ]a, b[ où q(theta) = c, triés."""
    A, B, C = piece.A, piece.B, piece.C - c
    if A > 0:
        disc = B * B - 4.0 * A * C
        if disc <= 0:
            return []
        r = math.sqrt(disc)
        roots = [(-B - r) / (2.0 * A), (-B + r) / (2.0 * A)]
    elif B != 0:
        roots = [-C / B]
    else:
        return []
    return [x for x in roots if piece.a < x < piece.b]


def min_with_constant(pieces, c, tau):
    """min{f(theta), c} : équation (6) de l'article. Les morceaux où c gagne
    prennent la dernière rupture tau."""
    out = []
    for p in pieces:
        for q in split(p, crossings(p, c)):
            if q.value((q.a + q.b) / 2.0) > c:
                q = Piece(q.a, q.b, 0.0, 0.0, c, tau)
            out.append(q)
    return merge(out)


def add_loss(pieces, lpieces):
    """f(theta) + gamma(y; theta), gamma étant donnée par ses morceaux (a, b, A, B, C)."""
    breaks = sorted({lp[0] for lp in lpieces[1:]})
    out = []
    for p in pieces:
        for q in split(p, [x for x in breaks if p.a < x < p.b]):
            mid = (q.a + q.b) / 2.0
            for a, b, A, B, C in lpieces:
                if a <= mid <= b:
                    q.A += A
                    q.B += B
                    q.C += C
                    break
            out.append(q)
    return merge(out)
