# Exact cone-containment criterion for convex polyhedra and vertex-defined convex bodies

We consider the same geometric setting as in the cylinder derivation. A point observer is located at $A \in \mathbb{R}^3$, a spherical occluder is given by center $C_s \in \mathbb{R}^3$ and radius $\rho > 0$, and the target object is a convex body. We focus here on target geometries that admit a **finite vertex representation**, in particular convex polyhedra such as cuboids, prisms, frustums, and generic convex bodies represented by the vertices of their convex hull.

The occlusion problem is to determine whether the target body is fully hidden from the observer by the spherical occluder. Under pure geometric occlusion, this is equivalent to requiring that every line segment from the observer to every point of the target intersect the occluding sphere. As in the cylindrical case, this line-of-sight condition can be reformulated in terms of containment in the shadow cone induced by the observer and the sphere, together with the necessary depth ordering.

Let
$$
d = \|C_s - A\|,
\qquad
a = \frac{C_s - A}{\|C_s - A\|},
\qquad
\alpha = \arcsin\!\left(\frac{\rho}{d}\right),
$$
assuming $d>\rho$. The associated shadow cone is
$$
\mathcal{K}(A,a,\alpha)
=
\left\{
X \in \mathbb{R}^3 \setminus \{A\}
\;\middle|\;
\frac{\langle X-A,a\rangle}{\|X-A\|}
\ge
\cos\alpha
\right\}.
$$
This cone is a convex subset of $\mathbb{R}^3$. Therefore, once the target body is represented as a convex hull of finitely many points, complete containment in the cone can be characterized entirely in terms of those generating points.

Let $P \subset \mathbb{R}^3$ be a convex polytope with vertex set
$$
V = \{v_1,\dots,v_m\}.
$$
By definition,
$$
P = \operatorname{conv}(V),
$$
that is, $P$ is the convex hull of its vertices. Since the shadow cone $\mathcal{K}(A,a,\alpha)$ is convex, we immediately obtain the fundamental equivalence
$$
P \subseteq \mathcal{K}(A,a,\alpha)
\quad\Longleftrightarrow\quad
v_i \in \mathcal{K}(A,a,\alpha)\ \text{for all } i=1,\dots,m.
$$
The necessity is obvious: if the whole polytope is inside the cone, then every vertex is inside. The sufficiency follows from convexity: if all vertices lie in a convex set, then their convex hull also lies in that set. This observation completely resolves the cone-containment part of the occlusion test for any convex polyhedron.

The result is particularly important because it shows that no continuous boundary optimization is needed for polyhedral targets. In contrast to smooth or partially smooth bodies such as cylinders, where the boundary contains infinitely many points and a nontrivial extremum search is necessary, a convex polyhedron reduces exactly to finitely many point-in-cone tests. The decision problem is therefore finite-dimensional from the outset.

To make the criterion explicit, consider a point $X\in\mathbb{R}^3$. The cone membership condition is
$$
\frac{\langle X-A,a\rangle}{\|X-A\|}
\ge
\cos\alpha.
$$
Thus a polyhedron $P=\operatorname{conv}(v_1,\dots,v_m)$ is contained in the shadow cone if and only if
$$
\frac{\langle v_i-A,a\rangle}{\|v_i-A\|}
\ge
\cos\alpha
\qquad
\text{for all } i=1,\dots,m.
$$
This is an exact criterion. No approximation, discretization, or optimization over edges or faces is required. In particular, once the vertex set is known, the containment test is reduced to $m$ scalar comparisons.

As in the cylinder derivation, it is computationally convenient to transform the problem to a canonical coordinate frame. A rigid transformation is applied so that the observer becomes the origin and the cone axis aligns with the negative $z$-axis. In this aligned frame, a point $x=(x_1,x_2,x_3)$ lies in the cone if and only if
$$
\frac{-x_3}{\sqrt{x_1^2+x_2^2+x_3^2}} \ge \cos\alpha,
$$
or equivalently, in the physically relevant forward half-space,
$$
x_1^2+x_2^2 \le x_3^2 \tan^2\alpha,
\qquad
x_3<0.
$$
Therefore, after alignment, each vertex can be checked independently against this standard form of the cone. The entire polyhedron is contained in the cone if and only if all transformed vertices satisfy the above inequality.

This yields a unified exact criterion for several important classes of convex target geometries. A cuboid is a convex polyhedron with eight vertices, so full cone containment is equivalent to checking those eight vertices. A regular $N$-sided prism is a convex polyhedron with $2N$ vertices, so the test reduces to those $2N$ points. A frustum of a regular pyramid or prism also has a finite set of vertices, namely the vertices of the top and bottom polygons, and again exact containment is equivalent to testing them all. More generally, any convex body provided by the vertex set of its convex hull is treated in exactly the same way: if all extreme vertices are contained in the cone, then the whole body is contained; if one vertex lies outside, then the body is not fully contained.

It is useful to state this in theorem form. Let $P=\operatorname{conv}(v_1,\dots,v_m)$ be a convex polytope. Then
$$
P \subseteq \mathcal{K}(A,a,\alpha)
\quad\Longleftrightarrow\quad
\forall i,\ 
\frac{\langle v_i-A,a\rangle}{\|v_i-A\|}
\ge
\cos\alpha.
$$
This theorem underlies the implementations for cuboids, prisms, frustums, and vertex-defined generic convex bodies in the library. These implementations differ only in how the vertex set is generated from the geometric parameters of the body; the subsequent cone-containment logic is identical.

For completeness, it is worth noting why edges and faces do not need to be checked separately. Suppose every vertex of a polyhedron lies in the cone. Every point on an edge is a convex combination of the edge endpoints, hence lies in the cone by convexity. Every point in a face is a convex combination of the face vertices, hence also lies in the cone. Finally, every interior point of the polyhedron is a convex combination of the full vertex set, and therefore also lies in the cone. Thus the vertex criterion propagates automatically to the entire geometry. No additional face or edge verification can strengthen the result, because all such checks are already implied by convexity.

The geometric occlusion problem, however, is not exhausted by angular cone containment alone. A second condition is required: the target must lie on the physically correct side of the occluding sphere relative to the observer. Without this depth ordering condition, a body located between the observer and the sphere but still lying inside the infinite angular cone would be incorrectly classified as occluded, even though it is actually in front of the occluder. Therefore, complete geometric occlusion requires both angular containment and depth consistency.

In the library implementation, this requirement is enforced by a separate depth check. The exact mathematical formulation of depth ordering may be expressed in several equivalent ways depending on the application. Operationally, one needs to ensure that the target body lies beyond the relevant tangency envelope of the spherical occluder as seen from the observer, not merely within the same angular sector. For vertex-defined polyhedra, a sufficient practical strategy is to enforce the depth condition on all vertices. Since the body is the convex hull of those vertices, this guarantees the same ordering for the whole body under the adopted depth criterion. Therefore the final occlusion test for a convex polyhedron takes the form
$$
P \text{ is fully occluded}
\quad\Longleftrightarrow\quad
\Bigl(v_i \in \mathcal{K}(A,a,\alpha)\ \forall i\Bigr)
\ \text{and}\
\Bigl(\text{all vertices satisfy the depth ordering condition}\Bigr).
$$

This immediately gives exact decision procedures for the principal polyhedral targets implemented in the library. For a cuboid, one first computes its eight vertices from center, orientation axes, and dimensions, then checks all eight against the cone and the depth condition. For a prism, one computes the $N$ vertices of the bottom polygon and the corresponding $N$ vertices of the translated top polygon, then performs the same tests. For a frustum, one computes the vertices of the top and bottom polygons with their respective radii, and again checks them all. For a generic convex body defined explicitly by vertices, one applies the same criterion directly to the supplied vertex set.

The computational complexity of this procedure is linear in the number of vertices. If a polyhedron has $m$ vertices, the cone-containment stage requires $m$ point-in-cone tests, each involving only a fixed number of arithmetic operations, so the complexity is $O(m)$. For standard shapes such as cuboids, prisms of fixed order, and frustums of fixed order, this is effectively constant time per query. In contrast to sampling-based surface methods, whose cost grows with the number of sampled points and whose reliability depends on sampling density, the vertex criterion is exact for polyhedral bodies and uses only the true extreme points of the geometry.

It is also important to distinguish between two kinds of “generic convex body” support that may arise in practice. If the convex body is given by the vertices of its convex hull, then the above theorem applies exactly and the resulting occlusion decision is exact. If, however, the body is provided only through a support function and no exact vertex representation is available, then one cannot in general recover exact cone containment merely by sampling finitely many support directions. Directional sampling of a support function may be useful as a practical approximation, but it is not mathematically equivalent to exact containment unless the relevant extremal directions are characterized analytically. Therefore, in the current library architecture, exact guarantees apply to vertex-defined convex bodies, while support-function-only handling should be interpreted as an approximate practical path rather than an exact theorem-level result.

This distinction is conceptually important. The exactness of the polyhedral criterion comes from the finite extremal structure of a convex polytope: all necessary information is concentrated at the vertices. A general smooth convex body does not share this property in finite form, because its boundary may contain infinitely many distinct normal directions and infinitely many candidate extremal points. In such cases, either a dedicated analytical extremum derivation is needed, as for the cylinder, or one must accept an approximation. The polyhedral case is therefore exact not because it is merely “simpler in practice”, but because convexity and finite vertex representation collapse the infinite boundary problem into a finite set of exact tests.

In summary, complete geometric occlusion of a convex polyhedron by a spherical occluder from a point observer is reduced exactly to two conditions imposed on its vertices: cone containment and correct depth ordering. This yields a unified exact framework covering cuboids, prisms, frustums, and all convex bodies supplied by explicit vertex representation. The resulting decision procedure is deterministic, finite, and free of surface sampling. It complements the quartic-based analytical treatment of cylinders and forms the second major branch of the library’s occlusion framework: smooth-boundary convex bodies are handled through continuous extremum analysis, while polyhedral convex bodies are handled through exact vertex containment in a convex cone.