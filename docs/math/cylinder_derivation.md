# Exact analytical criterion for complete occlusion of a cylinder by a spherical occluder

We consider the following geometric occlusion problem in three-dimensional Euclidean space. A point observer is located at $A \in \mathbb{R}^3$, a spherical occluder is given by its center $C_s \in \mathbb{R}^3$ and radius $\rho > 0$, and the target object is a finite circular cylinder. We consider pure geometric occlusion only: no transparency, diffraction, or radiometric effects are involved. The question is whether the cylinder is **fully occluded** from the observer by the sphere, i.e. whether every line segment from the observer to every point of the cylinder intersects the occluding sphere.

The key geometric fact is that the spherical occluder induces a shadow cone (umbra) with apex at the observer. Therefore, complete occlusion is equivalent to complete containment of the target body in that cone, together with the required depth ordering. For a convex target body, this converts the line-of-sight problem into a cone containment problem. In the cylindrical case, this containment test admits an exact analytical reduction to a quartic polynomial.

Let the cylinder be given by center $C_0 \in \mathbb{R}^3$, unit axis direction $n \in \mathbb{R}^3$, radius $r > 0$, and height $h > 0$. Its solid geometry is
$$
\mathrm{Cyl}(C_0,n,r,h)
=
\left\{
C_0 + t n + \xi \;\middle|\;
t \in \left[-\frac h2,\frac h2\right],\;
\xi \perp n,\;
\|\xi\| \le r
\right\}.
$$
Its top and bottom circular rims are centered at
$$
C_{\mathrm{top}} = C_0 + \frac h2 n,
\qquad
C_{\mathrm{bot}} = C_0 - \frac h2 n,
$$
and their boundaries are circles in planes orthogonal to $n$.

The shadow cone induced by observer $A$ and sphere $(C_s,\rho)$ is determined as follows. Let
$$
d = \|C_s - A\|,
\qquad
a = \frac{C_s - A}{\|C_s - A\|}.
$$
Assuming $d > \rho$, the half-angle of the cone is
$$
\alpha = \arcsin\!\left(\frac{\rho}{d}\right),
\qquad
\cos\alpha = \sqrt{1-\frac{\rho^2}{d^2}}.
$$
The cone consists of all points $X \neq A$ such that the angle between $X-A$ and the axis direction $a$ is at most $\alpha$, namely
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
Geometrically, complete occlusion of the target body requires that the entire body lie in this cone and be located in the physically correct half-space behind the tangent envelope of the sphere as seen from the observer.

For a convex cylinder, containment in the cone can be reduced to containment of the two circular rims. The reason is that the solid cylinder is exactly the convex hull of the top and bottom circular rims. Since the shadow cone is convex, if both circular rims are contained in the cone, then their convex hull is also contained in the cone. Conversely, if the whole cylinder is contained in the cone, then in particular both rims are contained. Hence the cylinder is fully contained in the cone if and only if both circular rims are fully contained in the cone. This reduces the three-dimensional body containment problem to two identical circle-in-cone subproblems.

We now derive an exact criterion for deciding whether a given circle is fully contained in the cone. Consider one circular rim with center $C$, radius $r$, and an orthonormal basis $u,v$ spanning its plane. Its parameterization is
$$
P(\phi)=C+r(u\cos\phi+v\sin\phi),
\qquad
\phi\in[0,2\pi).
$$
The circle is fully contained in the cone if and only if
$$
\frac{\langle P(\phi)-A,a\rangle}{\|P(\phi)-A\|}
\ge
\cos\alpha
\qquad
\text{for all } \phi\in[0,2\pi).
$$
Equivalently, defining
$$
f(\phi)=\frac{\langle P(\phi)-A,a\rangle}{\|P(\phi)-A\|},
$$
the circle is inside the cone if and only if
$$
\min_{\phi\in[0,2\pi)} f(\phi)\ge \cos\alpha.
$$

To eliminate unnecessary geometric degrees of freedom, we transform the problem to a canonical coordinate frame. Translate the space so that the observer $A$ becomes the origin, and rotate the coordinate system so that the cone axis $a$ aligns with the negative $z$-axis. After this rigid transformation, the observer is at the origin, the cone axis is $(0,0,-1)^T$, and the target circle remains a circle with the same radius. In this aligned frame, the cone is
$$
\mathcal{K}
=
\left\{
(x,y,z)\in\mathbb{R}^3
\;\middle|\;
\frac{-z}{\sqrt{x^2+y^2+z^2}}
\ge
\cos\alpha
\right\}.
$$
For points lying in the physically relevant forward direction of the cone, this is equivalent to
$$
x^2+y^2 \le z^2\tan^2\alpha,
\qquad
z<0.
$$
In the aligned frame we continue to denote the circle center by $C$, and write
$$
P(\phi)=C+r(u\cos\phi+v\sin\phi),
$$
where now the cone axis is fixed as $(0,0,-1)^T$. The containment objective becomes
$$
f(\phi)=\frac{-z(\phi)}{\|P(\phi)\|}.
$$
Thus the problem is reduced to minimizing a scalar rational trigonometric function over one angular parameter.

Since only the extrema of $f$ matter, and since in the relevant domain $f(\phi)>0$, it is convenient to minimize its square
$$
F(\phi)=f(\phi)^2
=
\frac{z(\phi)^2}{\|P(\phi)\|^2}.
$$
The extrema of $f$ and $F$ coincide wherever $f>0$. Introduce
$$
A(\phi)=z(\phi)^2,
\qquad
B(\phi)=\|P(\phi)\|^2.
$$
Then
$$
F(\phi)=\frac{A(\phi)}{B(\phi)}.
$$
Differentiating and setting the derivative to zero gives the stationarity condition
$$
A'(\phi)B(\phi)-A(\phi)B'(\phi)=0.
$$
Since $B(\phi)>0$ for all points distinct from the apex, this is the exact critical point equation.

We now expand this equation explicitly. Write the $z$-components
$$
c_z = C_z,
\qquad
u_z = u_z,
\qquad
v_z = v_z,
$$
and define
$$
A_1 = \langle C,u\rangle,
\qquad
A_2 = \langle C,v\rangle,
\qquad
B = \|C\|^2 + r^2.
$$
Because $u$ and $v$ are orthonormal, we have
$$
P(\phi)=C+r(u\cos\phi+v\sin\phi),
$$
$$
z(\phi)=c_z+r u_z\cos\phi+r v_z\sin\phi,
$$
and therefore
$$
A(\phi)=\bigl(c_z+r u_z\cos\phi+r v_z\sin\phi\bigr)^2.
$$
Differentiating yields
$$
A'(\phi)
=
2\bigl(c_z+r u_z\cos\phi+r v_z\sin\phi\bigr)\,
r(-u_z\sin\phi+v_z\cos\phi).
$$
Similarly,
$$
B(\phi)=\|P(\phi)\|^2
=
\|C\|^2+r^2+2r(\langle C,u\rangle\cos\phi+\langle C,v\rangle\sin\phi),
$$
hence
$$
B(\phi)=B+2r(A_1\cos\phi+A_2\sin\phi),
$$
and
$$
B'(\phi)=2r(-A_1\sin\phi+A_2\cos\phi).
$$

Substituting these expressions into the stationarity equation and factoring out the common terms yields a trigonometric equation of the form
$$
K_1\sin^2\phi + K_2\cos^2\phi + K_3\sin\phi\cos\phi
+K_4\sin\phi + K_5\cos\phi = 0,
$$
with coefficients
$$
K_1 = 2rA_2u_z-rv_zA_1,
$$
$$
K_2 = -2rA_1v_z+ru_zA_2,
$$
$$
K_3 = rA_1u_z-rA_2v_z,
$$
$$
K_4 = Bu_z-c_zA_1,
$$
$$
K_5 = -Bv_z+c_zA_2.
$$
This equation is exact: every critical point of $F$ in the aligned frame satisfies it.

To convert this trigonometric stationarity condition into an algebraic one, apply the Weierstrass substitution
$$
s=\tan(\phi/2),
\qquad
\sin\phi=\frac{2s}{1+s^2},
\qquad
\cos\phi=\frac{1-s^2}{1+s^2}.
$$
Substituting these identities into the trigonometric equation and multiplying through by $(1+s^2)^2$ eliminates all denominators and leads to a quartic polynomial equation
$$
p_4 s^4+p_3 s^3+p_2 s^2+p_1 s+p_0=0,
$$
where
$$
p_4 = K_2-K_5,
\qquad
p_3 = 2(K_4-K_3),
\qquad
p_2 = 4K_1-2K_2,
\qquad
p_1 = 2(K_4+K_3),
\qquad
p_0 = K_2+K_5.
$$
Thus the continuous extremum search on the circle is reduced exactly to finding the real roots of a quartic polynomial.

Every real root $s_i$ corresponds to a candidate angular parameter
$$
\phi_i = 2\arctan(s_i).
$$
Because the Weierstrass map does not cover the point $\phi=\pi$, that angle must be tested separately. Therefore the complete set of candidates for extrema of $F$ consists of all angles obtained from the real roots of the quartic together with $\phi=\pi$. Evaluating
$$
f(\phi)=\frac{-z(\phi)}{\|P(\phi)\|}
$$
at all such candidate points yields the exact minimum of $f$ on the circle. The circle is fully contained in the cone if and only if that minimum is not smaller than $\cos\alpha$.

Applying this procedure to both cylinder rims gives the complete occlusion criterion for the cylinder. Let
$$
f_{\min}^{\mathrm{top}}
=
\min_{\phi\in[0,2\pi)} f_{\mathrm{top}}(\phi),
\qquad
f_{\min}^{\mathrm{bot}}
=
\min_{\phi\in[0,2\pi)} f_{\mathrm{bot}}(\phi).
$$
Then the finite cylinder is fully contained in the shadow cone if and only if
$$
f_{\min}^{\mathrm{top}}\ge \cos\alpha
\qquad\text{and}\qquad
f_{\min}^{\mathrm{bot}}\ge \cos\alpha.
$$
With the additional physically required depth ordering condition, this is equivalent to complete geometric occlusion of the cylinder by the sphere from the observer.

The resulting algorithm is exact up to numerical floating-point precision and requires only a constant number of vector operations and the solution of two quartic equations per cylinder. In particular, the algorithmic complexity per query is $O(1)$. This is fundamentally different from sampling-based methods, whose runtime and reliability both depend on the chosen sampling density. In ordinary scenes, dense sampling may approximate the correct answer reasonably well; however, in near-boundary or near-tangent configurations, sampling can miss arbitrarily small visible leakage regions. The analytical criterion derived above avoids this issue entirely by solving the underlying continuous extremum problem directly.

From an implementation perspective, the quartic equation may be solved either through a robust polynomial root routine such as a companion-matrix eigenvalue method or an equivalent numerically stable root finder. After obtaining the real candidate roots, one evaluates the original geometric objective $f(\phi)$ rather than relying solely on transformed expressions, thereby keeping the final containment test directly tied to the original geometry. This also ensures that degenerate lower-degree cases, such as quartics collapsing to cubics or quadratics, can be handled uniformly in code without changing the underlying mathematical criterion.

In summary, complete occlusion of a cylinder by a spherical occluder from a point observer can be reduced exactly to a pair of circle containment problems, and each such containment problem can be reduced exactly to the solution of a quartic polynomial. This provides a closed analytical decision pipeline for cylinder occlusion under spherical occlusion, replacing approximate surface sampling by a deterministic geometric computation.