"""
飞行器遥测数据分析与控制系统
数值分析大作业 - Python版本

包含：
1. 拉格朗日/牛顿插值 - 数据恢复
2. 最小二乘法多项式回归 - 模型构建
3. 牛顿迭代法 - 落地时间预测
4. 超松弛迭代法(SOR) - 引擎推力解算
"""

import math

# ======================== 第一部分：数据读取与恢复 ========================

def read_csv(filename):
    """读取CSV文件，返回时间和高度列表"""
    time_data = []
    height_data = []
    
    with open(filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        # 跳过标题行
        for line in lines[1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(' ', '').split(',')
            t = float(parts[0])
            h = parts[1]
            time_data.append(t)
            if h == 'NaN' or h == 'nan':
                height_data.append(None)  # 用None表示缺失值
            else:
                height_data.append(float(h))
    
    return time_data, height_data


def lagrange_interpolation(x_points, y_points, x):
    """
    拉格朗日插值
    x_points: 已知x坐标列表
    y_points: 已知y坐标列表
    x: 需要插值的点
    返回: 插值结果
    """
    n = len(x_points)
    result = 0.0
    
    for i in range(n):
        # 计算拉格朗日基函数 L_i(x)
        Li = 1.0
        for j in range(n):
            if i != j:
                Li *= (x - x_points[j]) / (x_points[i] - x_points[j])
        result += y_points[i] * Li
    
    return result


def newton_divided_difference(x_points, y_points):
    """
    计算牛顿插值的差商表
    返回差商系数列表
    """
    n = len(x_points)
    # 创建差商表
    coef = [y for y in y_points]  # 复制y值作为第0阶差商
    
    for j in range(1, n):
        for i in range(n - 1, j - 1, -1):
            coef[i] = (coef[i] - coef[i-1]) / (x_points[i] - x_points[i-j])
    
    return coef


def newton_interpolation(x_points, y_points, x):
    """
    牛顿插值
    x_points: 已知x坐标列表
    y_points: 已知y坐标列表
    x: 需要插值的点
    返回: 插值结果
    """
    coef = newton_divided_difference(x_points, y_points)
    n = len(x_points)
    
    # 使用霍纳法则计算插值多项式
    result = coef[n-1]
    for i in range(n - 2, -1, -1):
        result = result * (x - x_points[i]) + coef[i]
    
    return result


def recover_missing_data(time_data, height_data):
    """
    使用插值恢复缺失数据
    使用 t=4,5 和 t=9,10 的数据点进行插值
    """
    # 提取已知数据点 t=4,5,9,10
    known_t = [4.0, 5.0, 9.0, 10.0]
    known_h = [height_data[4], height_data[5], height_data[9], height_data[10]]
    
    print("=" * 60)
    print("第一部分：数据恢复（插值）")
    print("=" * 60)
    print(f"\n已知数据点：")
    for t, h in zip(known_t, known_h):
        print(f"  t = {t:.1f}s, h = {h:.2f}m")
    
    # 计算缺失点的插值
    missing_t = [6.0, 7.0, 8.0]
    recovered_h = []
    
    print(f"\n使用拉格朗日插值恢复数据：")
    for t in missing_t:
        h_lagrange = lagrange_interpolation(known_t, known_h, t)
        h_newton = newton_interpolation(known_t, known_h, t)
        recovered_h.append(h_lagrange)
        print(f"  t = {t:.1f}s: 拉格朗日插值 h = {h_lagrange:.4f}m, 牛顿插值 h = {h_newton:.4f}m")
    
    # 更新数据
    height_data_recovered = height_data.copy()
    for i, t in enumerate(missing_t):
        idx = int(t)
        height_data_recovered[idx] = recovered_h[i]
    
    print(f"\n恢复后的完整数据：")
    for t, h in zip(time_data, height_data_recovered):
        status = "(恢复)" if t in missing_t else ""
        print(f"  t = {t:.1f}s, h = {h:.4f}m {status}")
    
    return height_data_recovered


# ======================== 第二部分：模型构建与回归 ========================

def polynomial_regression(x_data, y_data, degree):
    """
    多项式回归（最小二乘法）
    不使用外部库，手动实现
    返回: 系数列表 [c, b, a] 对于 ax^2 + bx + c
    """
    n = len(x_data)
    m = degree + 1  # 系数个数
    
    # 构建范德蒙德矩阵的转置乘积 (X^T * X) 和 (X^T * y)
    # 正规方程: (X^T * X) * coeffs = X^T * y
    
    # 计算 X^T * X (m x m 矩阵)
    XTX = [[0.0] * m for _ in range(m)]
    for i in range(m):
        for j in range(m):
            for k in range(n):
                XTX[i][j] += x_data[k] ** (i + j)
    
    # 计算 X^T * y (m x 1 向量)
    XTy = [0.0] * m
    for i in range(m):
        for k in range(n):
            XTy[i] += (x_data[k] ** i) * y_data[k]
    
    # 使用高斯消元法求解线性方程组
    coeffs = gauss_elimination(XTX, XTy)
    
    return coeffs


def gauss_elimination(A, b):
    """
    高斯消元法求解线性方程组 Ax = b
    返回解向量 x
    """
    n = len(b)
    # 创建增广矩阵
    aug = [row[:] + [b[i]] for i, row in enumerate(A)]
    
    # 前向消元（带部分主元选取）
    for col in range(n):
        # 找主元
        max_row = col
        for row in range(col + 1, n):
            if abs(aug[row][col]) > abs(aug[max_row][col]):
                max_row = row
        aug[col], aug[max_row] = aug[max_row], aug[col]
        
        # 消元
        for row in range(col + 1, n):
            if aug[col][col] != 0:
                factor = aug[row][col] / aug[col][col]
                for j in range(col, n + 1):
                    aug[row][j] -= factor * aug[col][j]
    
    # 回代
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = aug[i][n]
        for j in range(i + 1, n):
            x[i] -= aug[i][j] * x[j]
        if aug[i][i] != 0:
            x[i] /= aug[i][i]
    
    return x


def evaluate_polynomial(coeffs, x):
    """计算多项式在x点的值"""
    result = 0.0
    for i, c in enumerate(coeffs):
        result += c * (x ** i)
    return result


def calculate_mse_rmse(x_data, y_data, coeffs):
    """计算均方误差(MSE)和均方根误差(RMSE)"""
    n = len(x_data)
    mse = 0.0
    for i in range(n):
        y_pred = evaluate_polynomial(coeffs, x_data[i])
        mse += (y_data[i] - y_pred) ** 2
    mse /= n
    rmse = math.sqrt(mse)
    return mse, rmse


def model_fitting(time_data, height_data):
    """
    模型构建与回归分析
    比较线性拟合和二次拟合
    """
    print("\n" + "=" * 60)
    print("第二部分：模型构建与回归")
    print("=" * 60)
    
    # 线性拟合 (h = bt + c)
    linear_coeffs = polynomial_regression(time_data, height_data, 1)
    linear_mse, linear_rmse = calculate_mse_rmse(time_data, height_data, linear_coeffs)
    
    print(f"\n1. 线性拟合 (h = bt + c):")
    print(f"   h(t) = {linear_coeffs[1]:.6f}t + {linear_coeffs[0]:.6f}")
    print(f"   MSE  = {linear_mse:.6f}")
    print(f"   RMSE = {linear_rmse:.6f}")
    
    # 二次拟合 (h = at^2 + bt + c)
    quadratic_coeffs = polynomial_regression(time_data, height_data, 2)
    quadratic_mse, quadratic_rmse = calculate_mse_rmse(time_data, height_data, quadratic_coeffs)
    
    print(f"\n2. 二次拟合 (h = at² + bt + c):")
    print(f"   h(t) = {quadratic_coeffs[2]:.6f}t² + {quadratic_coeffs[1]:.6f}t + {quadratic_coeffs[0]:.6f}")
    print(f"   MSE  = {quadratic_mse:.6f}")
    print(f"   RMSE = {quadratic_rmse:.6f}")
    
    # 模型比较
    print(f"\n3. 模型比较分析：")
    print(f"   线性模型 RMSE: {linear_rmse:.6f}")
    print(f"   二次模型 RMSE: {quadratic_rmse:.6f}")
    print(f"   RMSE改善比例: {(linear_rmse - quadratic_rmse) / linear_rmse * 100:.2f}%")
    
    print(f"\n4. 为什么二次模型更适合？")
    print(f"   - 物理原理：在重力作用下，忽略空气阻力变化时，垂直运动满足 h = h₀ + v₀t - ½gt²")
    print(f"   - 统计证据：二次模型的RMSE({quadratic_rmse:.4f})远小于线性模型({linear_rmse:.4f})")
    print(f"   - 从数据趋势看，高度先增后减，呈抛物线形态，线性模型无法捕捉这种非线性关系")
    
    print(f"\n5. 最终拟合函数：")
    a, b, c = quadratic_coeffs[2], quadratic_coeffs[1], quadratic_coeffs[0]
    print(f"   h(t) = {a:.6f}t² + {b:.6f}t + {c:.6f}")
    
    return quadratic_coeffs


# ======================== 第三部分：落地时间预测 ========================

def h_function(coeffs, t):
    """高度函数 h(t)"""
    return evaluate_polynomial(coeffs, t)


def h_derivative(coeffs, t):
    """高度函数的导数 h'(t)"""
    # 对于 h = c + bt + at^2, h' = b + 2at
    return coeffs[1] + 2 * coeffs[2] * t


def newton_method(coeffs, x0, tol=1e-8, max_iter=100):
    """
    牛顿迭代法求解 h(t) = 0
    x0: 初始猜测值
    tol: 容差
    max_iter: 最大迭代次数
    """
    x = x0
    print(f"\n牛顿迭代法求解过程：")
    print(f"{'迭代次数':<10}{'t值':<20}{'h(t)':<20}{'h导数':<15}")
    print("-" * 65)
    
    for i in range(max_iter):
        fx = h_function(coeffs, x)
        dfx = h_derivative(coeffs, x)
        
        print(f"{i:<10}{x:<20.10f}{fx:<20.10f}{dfx:<15.6f}")
        
        if abs(fx) < tol:
            print(f"\n收敛！在第 {i} 次迭代后达到容差要求")
            return x, i
        
        if abs(dfx) < 1e-12:
            print("警告：导数接近零，迭代可能发散")
            break
        
        x = x - fx / dfx
    
    print(f"\n达到最大迭代次数 {max_iter}")
    return x, max_iter


def secant_method(coeffs, x0, x1, tol=1e-8, max_iter=100):
    """
    割线法求解 h(t) = 0
    x0, x1: 两个初始猜测值
    """
    print(f"\n割线法求解过程：")
    print(f"{'迭代次数':<10}{'t值':<20}{'h(t)':<20}")
    print("-" * 50)
    
    f0 = h_function(coeffs, x0)
    f1 = h_function(coeffs, x1)
    
    for i in range(max_iter):
        print(f"{i:<10}{x1:<20.10f}{f1:<20.10f}")
        
        if abs(f1) < tol:
            print(f"\n收敛！在第 {i} 次迭代后达到容差要求")
            return x1, i
        
        if abs(f1 - f0) < 1e-12:
            print("警告：两点函数值相近，迭代可能失败")
            break
        
        # 割线法迭代公式
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        
        x0, f0 = x1, f1
        x1 = x2
        f1 = h_function(coeffs, x1)
    
    print(f"\n达到最大迭代次数 {max_iter}")
    return x1, max_iter


def predict_landing_time(coeffs):
    """预测落地时间"""
    print("\n" + "=" * 60)
    print("第三部分：落地时间预测")
    print("=" * 60)
    
    # 使用牛顿迭代法
    t0 = 14.0  # 初始猜测值
    landing_time_newton, iter_newton = newton_method(coeffs, t0)
    
    print(f"\n牛顿迭代法结果：")
    print(f"   落地时间 t = {landing_time_newton:.8f} 秒")
    print(f"   验证 h({landing_time_newton:.6f}) = {h_function(coeffs, landing_time_newton):.2e}")
    
    # 使用割线法验证
    landing_time_secant, iter_secant = secant_method(coeffs, 13.0, 14.0)
    
    print(f"\n割线法结果：")
    print(f"   落地时间 t = {landing_time_secant:.8f} 秒")
    print(f"   验证 h({landing_time_secant:.6f}) = {h_function(coeffs, landing_time_secant):.2e}")
    
    # 分析为什么不适合用二分法
    print(f"\n为什么不适合使用二分法？")
    print(f"   1. 二分法要求在区间端点函数值异号，即需要找到 h(a) < 0 且 h(b) > 0 的区间")
    print(f"   2. 我们的数据范围是 t ∈ [0, 14]，在此范围内 h(t) 始终为正")
    print(f"   3. 落地时间 t ≈ {landing_time_newton:.2f}s 在已知数据范围之外")
    print(f"   4. 如果不知道根的大致位置，很难确定合适的搜索区间")
    print(f"   5. 牛顿法和割线法可以从数据范围内的点出发，向外推断找到根")
    
    return landing_time_newton


# ======================== 第四部分：引擎推力解算 ========================

def sor_method(A, b, omega, x0, tol=1e-6, max_iter=1000):
    """
    超松弛迭代法(SOR)求解线性方程组 Ax = b
    A: 系数矩阵
    b: 右端向量
    omega: 松弛因子
    x0: 初始猜测
    tol: 容差
    """
    n = len(b)
    x = x0.copy()
    
    print(f"\n超松弛迭代法(SOR)求解过程：")
    print(f"松弛因子 ω = {omega}")
    print(f"初始值 x₀ = {x0}")
    print(f"容差 tol = {tol}")
    print(f"\n{'迭代次数':<10}{'x1':<15}{'x2':<15}{'x3':<15}{'误差':<15}")
    print("-" * 70)
    
    for k in range(max_iter):
        x_old = x.copy()
        
        for i in range(n):
            sigma = 0.0
            for j in range(n):
                if j != i:
                    sigma += A[i][j] * x[j]
            
            # SOR迭代公式
            x[i] = (1 - omega) * x_old[i] + omega * (b[i] - sigma) / A[i][i]
        
        # 计算误差（无穷范数）
        error = max(abs(x[i] - x_old[i]) for i in range(n))
        
        if k < 20 or k % 10 == 0 or error < tol:
            print(f"{k+1:<10}{x[0]:<15.8f}{x[1]:<15.8f}{x[2]:<15.8f}{error:<15.2e}")
        
        if error < tol:
            print(f"\n收敛！在第 {k+1} 次迭代后达到容差要求")
            return x, k + 1
    
    print(f"\n警告：达到最大迭代次数 {max_iter}，可能未收敛")
    return x, max_iter


def solve_thrust_equations():
    """求解引擎推力方程"""
    print("\n" + "=" * 60)
    print("第四部分：引擎推力解算")
    print("=" * 60)
    
    print(f"\n方程组：")
    print(f"   4x₁ + 3x₂       = 24")
    print(f"   3x₁ + 4x₂ - x₃  = 30")
    print(f"       - x₂ + 4x₃  = -24")
    
    # 系数矩阵
    A = [
        [4.0, 3.0, 0.0],
        [3.0, 4.0, -1.0],
        [0.0, -1.0, 4.0]
    ]
    
    # 右端向量
    b = [24.0, 30.0, -24.0]
    
    # 初始值
    x0 = [1.0, 1.0, 1.0]
    
    # 松弛因子
    omega = 1.25
    
    # 求解
    solution, iterations = sor_method(A, b, omega, x0, tol=1e-6)
    
    print(f"\n求解结果：")
    print(f"   x₁ = {solution[0]:.8f}")
    print(f"   x₂ = {solution[1]:.8f}")
    print(f"   x₃ = {solution[2]:.8f}")
    print(f"   收敛所需迭代次数: {iterations}")
    
    # 验证解
    print(f"\n验证（代入原方程）：")
    eq1 = 4*solution[0] + 3*solution[1]
    eq2 = 3*solution[0] + 4*solution[1] - solution[2]
    eq3 = -solution[1] + 4*solution[2]
    print(f"   4x₁ + 3x₂       = {eq1:.6f} (应为 24)")
    print(f"   3x₁ + 4x₂ - x₃  = {eq2:.6f} (应为 30)")
    print(f"       - x₂ + 4x₃  = {eq3:.6f} (应为 -24)")
    
    return solution, iterations


# ======================== 主程序 ========================

def main():
    print("=" * 60)
    print("      飞行器遥测数据分析与控制系统")
    print("         数值分析大作业 - Python版本")
    print("=" * 60)
    
    # 读取数据
    filename = "第一题数据-data.csv"
    time_data, height_data = read_csv(filename)
    
    print(f"\n原始数据读取完成，共 {len(time_data)} 个数据点")
    print(f"缺失数据位置: t = 6, 7, 8 秒")
    
    # 第一部分：数据恢复
    height_recovered = recover_missing_data(time_data, height_data)
    
    # 第二部分：模型构建与回归
    quadratic_coeffs = model_fitting(time_data, height_recovered)
    
    # 第三部分：落地时间预测
    landing_time = predict_landing_time(quadratic_coeffs)
    
    # 第四部分：引擎推力解算
    thrust_solution, sor_iterations = solve_thrust_equations()
    
    # 总结
    print("\n" + "=" * 60)
    print("                    结果总结")
    print("=" * 60)
    print(f"\n1. 数据恢复（插值结果）：")
    print(f"   t=6s: h = {height_recovered[6]:.4f}m")
    print(f"   t=7s: h = {height_recovered[7]:.4f}m")
    print(f"   t=8s: h = {height_recovered[8]:.4f}m")
    
    a, b, c = quadratic_coeffs[2], quadratic_coeffs[1], quadratic_coeffs[0]
    print(f"\n2. 最佳拟合函数：")
    print(f"   h(t) = {a:.6f}t² + {b:.6f}t + {c:.6f}")
    
    print(f"\n3. 预测落地时间：")
    print(f"   t = {landing_time:.6f} 秒")
    
    print(f"\n4. 引擎推力解算：")
    print(f"   x₁ = {thrust_solution[0]:.6f}")
    print(f"   x₂ = {thrust_solution[1]:.6f}")
    print(f"   x₃ = {thrust_solution[2]:.6f}")
    print(f"   SOR迭代次数: {sor_iterations}")


if __name__ == "__main__":
    main()
