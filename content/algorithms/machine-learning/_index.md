---
title: "机器学习算法"
date: 2024-01-01
draft: false
description: "机器学习领域核心算法原理详解"
weight: 3
---

# 机器学习算法原理

机器学习是人工智能的核心基础，通过算法让计算机从数据中学习模式和规律。这里深入探讨机器学习领域的经典算法原理和现代发展。

## 核心算法分类

### 📊 监督学习
- **线性模型**: 线性回归、逻辑回归、岭回归
- **树模型**: 决策树、随机森林、梯度提升
- **支持向量机**: SVM的核技巧与优化
- **神经网络**: 多层感知机与反向传播

### 🔍 无监督学习
- **聚类算法**: K-means、层次聚类、DBSCAN
- **降维技术**: PCA、t-SNE、UMAP
- **密度估计**: 高斯混合模型、核密度估计
- **关联规则**: Apriori算法、FP-Growth

### 🎮 强化学习
- **价值函数**: Q-Learning、SARSA算法
- **策略梯度**: REINFORCE、Actor-Critic
- **深度强化学习**: DQN、PPO、SAC
- **多智能体**: 多智能体强化学习

### 🎯 半监督学习
- **自训练**: Self-training方法
- **协同训练**: Co-training算法
- **图半监督**: 标签传播算法
- **生成模型**: 半监督VAE、GAN

## 经典算法详解

### 线性回归
```python
# 最小二乘法的数学原理
# 目标函数: min ||Xw - y||²
# 解析解: w = (X^T X)^(-1) X^T y

class LinearRegression:
    def __init__(self):
        self.weights = None
        self.bias = None
    
    def fit(self, X, y):
        # 添加偏置项
        X_with_bias = np.column_stack([np.ones(X.shape[0]), X])
        # 正规方程求解
        theta = np.linalg.inv(X_with_bias.T @ X_with_bias) @ X_with_bias.T @ y
        self.bias = theta[0]
        self.weights = theta[1:]
    
    def predict(self, X):
        return X @ self.weights + self.bias
```

### 逻辑回归
```python
# Sigmoid函数与最大似然估计
# P(y=1|x) = σ(w^T x + b) = 1/(1 + exp(-(w^T x + b)))

class LogisticRegression:
    def __init__(self, learning_rate=0.01, max_iter=1000):
        self.lr = learning_rate
        self.max_iter = max_iter
        self.weights = None
        self.bias = None
    
    def sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -250, 250)))
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        for i in range(self.max_iter):
            # 前向传播
            z = X @ self.weights + self.bias
            predictions = self.sigmoid(z)
            
            # 计算梯度
            dw = (1/n_samples) * X.T @ (predictions - y)
            db = (1/n_samples) * np.sum(predictions - y)
            
            # 更新参数
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
```

### 决策树
```python
# 信息增益与基尼不纯度
# 信息增益: IG(S,A) = H(S) - Σ(|Sv|/|S|) * H(Sv)
# 基尼不纯度: Gini(S) = 1 - Σ(pi²)

class DecisionTreeNode:
    def __init__(self):
        self.feature_idx = None
        self.threshold = None
        self.left = None
        self.right = None
        self.value = None
        self.is_leaf = False

class DecisionTree:
    def __init__(self, max_depth=10, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None
    
    def gini_impurity(self, y):
        proportions = np.bincount(y) / len(y)
        return 1 - np.sum(proportions ** 2)
    
    def information_gain(self, X_column, y, threshold):
        parent_gini = self.gini_impurity(y)
        
        left_mask = X_column <= threshold
        right_mask = ~left_mask
        
        if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
            return 0
        
        n = len(y)
        left_gini = self.gini_impurity(y[left_mask])
        right_gini = self.gini_impurity(y[right_mask])
        
        weighted_gini = (np.sum(left_mask)/n) * left_gini + (np.sum(right_mask)/n) * right_gini
        return parent_gini - weighted_gini
```

### K-Means聚类
```python
# K-Means算法的核心思想
# 目标函数: min Σ Σ ||xi - μk||²

class KMeans:
    def __init__(self, k=3, max_iters=100, tol=1e-4):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.centroids = None
        self.labels = None
    
    def fit(self, X):
        n_samples, n_features = X.shape
        
        # 随机初始化聚类中心
        self.centroids = X[np.random.choice(n_samples, self.k, replace=False)]
        
        for _ in range(self.max_iters):
            # 分配样本到最近的聚类中心
            distances = np.sqrt(((X - self.centroids[:, np.newaxis])**2).sum(axis=2))
            self.labels = np.argmin(distances, axis=0)
            
            # 更新聚类中心
            new_centroids = np.array([X[self.labels == k].mean(axis=0) for k in range(self.k)])
            
            # 检查收敛
            if np.all(np.abs(self.centroids - new_centroids) < self.tol):
                break
                
            self.centroids = new_centroids
    
    def predict(self, X):
        distances = np.sqrt(((X - self.centroids[:, np.newaxis])**2).sum(axis=2))
        return np.argmin(distances, axis=0)
```

## 优化算法

### 梯度下降
- **批量梯度下降**: 使用全部数据计算梯度
- **随机梯度下降**: 单样本梯度更新
- **小批量梯度下降**: 平衡效率与稳定性
- **动量方法**: 加速收敛的优化技巧

### 自适应学习率
- **AdaGrad**: 自适应梯度算法
- **RMSprop**: 指数移动平均的改进
- **Adam**: 结合动量和自适应学习率
- **学习率调度**: 动态调整学习率策略

## 模型评估

### 分类评估
- **准确率**: 正确分类的比例
- **精确率**: 预测为正的样本中实际为正的比例
- **召回率**: 实际为正的样本中被正确预测的比例
- **F1分数**: 精确率和召回率的调和平均
- **AUC-ROC**: 受试者工作特征曲线下面积

### 回归评估
- **均方误差(MSE)**: 预测值与真实值差的平方均值
- **平均绝对误差(MAE)**: 预测值与真实值差的绝对值均值
- **决定系数(R²)**: 模型解释方差的比例
- **均方根误差(RMSE)**: MSE的平方根

### 聚类评估
- **轮廓系数**: 聚类质量的内在评估
- **调整兰德指数**: 聚类结果与真实标签的一致性
- **互信息**: 聚类与真实分布的相关性
- **Calinski-Harabasz指数**: 类间与类内方差比

## 模型选择

### 交叉验证
- **K折交叉验证**: 数据分割与模型评估
- **留一交叉验证**: 极端的交叉验证方法
- **分层交叉验证**: 保持类别分布的验证
- **时间序列交叉验证**: 时序数据的特殊处理

### 超参数优化
- **网格搜索**: 穷举搜索最优参数
- **随机搜索**: 随机采样参数空间
- **贝叶斯优化**: 基于概率模型的优化
- **遗传算法**: 进化计算的参数搜索

### 正则化技术
- **L1正则化**: Lasso回归的稀疏性
- **L2正则化**: Ridge回归的平滑性
- **弹性网络**: L1和L2的结合
- **Dropout**: 神经网络的随机失活

## 集成学习

### Bagging方法
- **随机森林**: 决策树的集成
- **Extra Trees**: 极端随机树
- **Bootstrap采样**: 有放回抽样的作用
- **特征随机性**: 增加模型多样性

### Boosting方法
- **AdaBoost**: 自适应提升算法
- **梯度提升**: 基于梯度的提升
- **XGBoost**: 极端梯度提升
- **LightGBM**: 轻量级梯度提升

### Stacking方法
- **元学习器**: 学习如何组合基学习器
- **交叉验证预测**: 避免过拟合的技巧
- **多层堆叠**: 深度集成学习
- **混合专家**: 不同专家的动态组合

## 特征工程

### 特征选择
- **过滤法**: 基于统计指标的选择
- **包装法**: 基于模型性能的选择
- **嵌入法**: 模型内置的特征选择
- **递归特征消除**: 逐步删除特征

### 特征变换
- **标准化**: 零均值单位方差
- **归一化**: 缩放到指定范围
- **对数变换**: 处理偏态分布
- **Box-Cox变换**: 幂变换族

### 特征构造
- **多项式特征**: 特征的高次项
- **交互特征**: 特征间的乘积
- **分箱**: 连续变量离散化
- **编码**: 类别变量的数值化

## 前沿发展

### 自动机器学习
- **AutoML**: 自动化机器学习流程
- **神经架构搜索**: 自动设计网络结构
- **超参数优化**: 自动调参技术
- **特征工程自动化**: 自动特征生成

### 可解释机器学习
- **LIME**: 局部可解释模型
- **SHAP**: 博弈论的特征重要性
- **注意力可视化**: 模型关注点分析
- **反事实解释**: 基于对比的解释

### 联邦学习
- **横向联邦**: 样本维度的联合学习
- **纵向联邦**: 特征维度的联合学习
- **隐私保护**: 差分隐私与安全聚合
- **通信优化**: 减少通信开销的方法

### 持续学习
- **灾难性遗忘**: 新任务对旧知识的影响
- **弹性权重巩固**: EWC算法
- **渐进神经网络**: 动态扩展网络
- **记忆重放**: 旧数据的有效利用

---

*机器学习是数据科学的核心，算法是智能的基石。理解这些经典算法的原理，有助于我们在面对新问题时选择合适的方法，并进行有效的改进和创新。*