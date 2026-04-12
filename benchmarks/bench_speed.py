import time
import numpy as np
import pandas as pd
from typing import List, Tuple
from occlusion_geometry import Point, Sphere, Cylinder, is_fully_occluded

# ============================================================
# 辅助方法：快速包围球判定 (作为极速基准)
# ============================================================
def bounding_sphere_check(observer, sphere, cylinder):
    """极其简单的包围球检查：如果圆柱的外接球都在锥内，则判定为遮挡"""
    # 计算圆柱外接球
    cyl_center = cylinder.center
    half_h = cylinder.height / 2
    # 外接球半径 R_obs = sqrt(r^2 + (h/2)^2)
    ext_radius = np.sqrt(cylinder.radius**2 + half_h**2)
    
    # 计算遮挡锥参数
    vec_to_s = sphere.center - observer.position
    dist_s = np.linalg.norm(vec_to_s)
    alpha = np.arcsin(sphere.radius / dist_s)
    axis = vec_to_s / dist_s
    
    # 检查圆柱中心到轴的角度
    vec_to_c = cyl_center - observer.position
    dist_c = np.linalg.norm(vec_to_c)
    cos_theta = np.dot(vec_to_c, axis) / dist_c
    theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))
    
    # 极简判定：圆柱中心角度 + 外接球张角 <= 锥半角
    phi_ext = np.arctan2(ext_radius, dist_c)
    return (theta + phi_ext) <= alpha

# ============================================================
# 辅助方法：重写采样法以便控制采样率
# ============================================================
def sampling_method(observer, sphere, cylinder, n_samples):
    """
    为了公平对比，这里实现一个高性能的向量化采样法。
    n_samples 是总采样数（侧面 + 底面）。
    """
    # 简单的表面采样逻辑
    n_side = int(n_samples * 0.6)
    n_cap = (n_samples - n_side) // 2
    
    points = []
    u, v = cylinder.get_circle_basis()
    axis = cylinder.axis
    
    # 侧面采样
    for h in np.linspace(-cylinder.height/2, cylinder.height/2, 10):
        for ang in np.linspace(0, 2*np.pi, n_side//10, endpoint=False):
            p = cylinder.center + h * axis + cylinder.radius * (np.cos(ang)*u + np.sin(ang)*v)
            points.append(p)
    
    # 端面采样 (简化)
    for cap_center in [cylinder.get_bottom_center(), cylinder.get_top_center()]:
        for ang in np.linspace(0, 2*np.pi, n_cap, endpoint=False):
            points.append(cap_center + cylinder.radius * (np.cos(ang)*u + np.sin(ang)*v))
    
    pts = np.array(points)
    
    # 向量化检查射线是否碰球
    obs = observer.position
    s_center = sphere.center
    s_rad_sq = sphere.radius**2
    
    for p in pts:
        d = p - obs
        oc = obs - s_center
        a = np.dot(d, d)
        b = 2 * np.dot(oc, d)
        c = np.dot(oc, oc) - s_rad_sq
        disc = b*b - 4*a*c
        if disc < 0: return False
        sqrt_d = np.sqrt(disc)
        t1, t2 = (-b-sqrt_d)/(2*a), (-b+sqrt_d)/(2*a)
        if not ((0 <= t1 <= 1) or (0 <= t2 <= 1)): return False
    return True

# ============================================================
# 主基准测试逻辑
# ============================================================
def run_benchmark(n_iterations=10000):
    rng = np.random.default_rng(2025)
    print(f"Generating {n_iterations} random scenarios...")
    
    scenarios = []
    for _ in range(n_iterations):
        obs_pos = rng.normal(0, 20, 3)
        s_center = obs_pos + rng.normal(0, 15, 3)
        s_radius = rng.uniform(2, 8)
        
        c_center = obs_pos + rng.normal(0, 20, 3)
        c_axis = rng.normal(0, 1, 3)
        c_axis /= np.linalg.norm(c_axis)
        
        cyl = Cylinder(c_center, c_axis, rng.uniform(0.5, 4), rng.uniform(1, 8))
        scenarios.append((Point(obs_pos), Sphere(s_center, s_radius), cyl))

    methods = [
        ("Analytical (Ours)", lambda o, s, c: is_fully_occluded(o, s, c)),
        ("Bounding Sphere", bounding_sphere_check),
        ("Sampling (N=100)", lambda o, s, c: sampling_method(o, s, c, 100)),
        ("Sampling (N=1000)", lambda o, s, c: sampling_method(o, s, c, 1000)),
        ("Sampling (N=5000)", lambda o, s, c: sampling_method(o, s, c, 5000)),
    ]

    results = []
    print(f"\n{'Method':<25} | {'Total Time (s)':<15} | {'Avg (ms)':<10} | {'QPS':<10}")
    print("-" * 70)

    for name, func in methods:
        # 预热预热 (JIT/Cache)
        func(*scenarios[0])
        
        start_time = time.perf_counter()
        for o, s, c in scenarios:
            _ = func(o, s, c)
        end_time = time.perf_counter()
        
        total_time = end_time - start_time
        avg_ms = (total_time / n_iterations) * 1000
        qps = n_iterations / total_time
        
        print(f"{name:<25} | {total_time:<15.4f} | {avg_ms:<10.4f} | {qps:<10.0f}")
        results.append({"Method": name, "Time": total_time, "Avg_ms": avg_ms, "QPS": qps})

    return pd.DataFrame(results)

if __name__ == "__main__":
    # 建议论文测试 100,000 次以获得稳定的统计数据
    df = run_benchmark(n_iterations=50000)
    
    # 导出 CSV 方便画图
    df.to_csv("speed_benchmark_results.csv", index=False)