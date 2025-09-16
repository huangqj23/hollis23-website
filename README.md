# Hollis的技能展示网站

这是一个基于Hugo构建的个人技能展示网站，展示我的技术技能、项目经验和学习笔记。

## 🌟 网站特色

- **技能展示**: 全面展示编程语言、框架和工具的掌握情况
- **算法原理**: 深入讲解计算机视觉、自然语言处理和机器学习算法
- **项目实验**: 展示实际项目经验和技术实现
- **学习笔记**: 分享日常学习心得和论文阅读笔记
- **响应式设计**: 支持桌面和移动设备访问
- **搜索功能**: 快速查找相关内容

## 🛠️ 技术栈

- **静态站点生成器**: [Hugo](https://gohugo.io/)
- **主题**: [PaperMod](https://github.com/adityatelange/hugo-PaperMod)
- **部署**: GitHub Pages
- **CI/CD**: GitHub Actions
- **样式**: CSS3 + 自定义样式
- **搜索**: Hugo内置搜索功能

## 📁 项目结构

```
hollis23/
├── .github/
│   └── workflows/
│       └── deploy.yml          # GitHub Actions部署配置
├── content/
│   ├── skills/                 # 技能展示页面
│   │   ├── frontend/
│   │   ├── backend/
│   │   ├── ai-ml/
│   │   └── tools/
│   ├── algorithms/             # 算法原理
│   │   ├── computer-vision/
│   │   ├── natural-language-processing/
│   │   └── machine-learning/
│   ├── projects/               # 项目实验
│   │   ├── cv-projects/
│   │   └── nlp-projects/
│   ├── notes/                  # 个人笔记
│   │   ├── daily-learning/
│   │   └── paper-reading/
│   ├── about.md                # 关于我
│   └── search.md               # 搜索页面
├── static/
│   ├── css/
│   │   └── custom.css          # 自定义样式
│   ├── js/
│   │   └── search.js           # 搜索功能脚本
│   └── images/                 # 图片资源
├── config.yaml                 # Hugo配置文件
└── README.md                   # 项目说明
```

## 🚀 快速开始

### 环境要求

- [Hugo](https://gohugo.io/installation/) (Extended版本 >= 0.121.0)
- [Git](https://git-scm.com/)
- [Node.js](https://nodejs.org/) (可选，用于开发工具)

### 本地运行

1. **克隆仓库**
   ```bash
   git clone https://github.com/hollis23/hollis23.github.io.git
   cd hollis23
   ```

2. **安装Hugo主题**
   ```bash
   git submodule add --depth=1 https://github.com/adityatelange/hugo-PaperMod.git themes/PaperMod
   git submodule update --init --recursive
   ```

3. **启动开发服务器**
   ```bash
   hugo server -D
   ```

4. **访问网站**
   打开浏览器访问 `http://localhost:1313`

### 构建生产版本

```bash
# 构建静态文件
hugo --minify

# 生成的文件在 public/ 目录中
```

## 📝 内容管理

### 添加新的技能页面

```bash
# 创建新的技能页面
hugo new skills/new-skill.md
```

### 添加新的项目

```bash
# 创建新的项目页面
hugo new projects/new-project.md
```

### 添加学习笔记

```bash
# 创建新的学习笔记
hugo new notes/daily-learning/new-note.md
```

### Front Matter模板

每个页面都应该包含以下Front Matter：

```yaml
---
title: "页面标题"
date: 2024-01-15T10:00:00+08:00
draft: false
description: "页面描述"
tags: ["标签1", "标签2"]
categories: ["分类"]
weight: 1
showToc: true
TocOpen: false
---
```

## 🎨 自定义样式

网站使用了自定义CSS样式，位于 `static/css/custom.css`。主要特色：

- 响应式设计
- 深色模式支持
- 卡片式布局
- 代码高亮优化
- 平滑动画效果

## 🔍 搜索功能

网站集成了Hugo内置的搜索功能：

- 支持全文搜索
- 实时搜索建议
- 搜索结果高亮
- 移动端友好

## 🚀 部署

### GitHub Pages部署

1. **推送代码到GitHub**
   ```bash
   git add .
   git commit -m "Update website content"
   git push origin main
   ```

2. **GitHub Actions自动部署**
   - 代码推送后，GitHub Actions会自动构建和部署网站
   - 部署完成后，网站将在 `https://hollis23.github.io` 可访问

### 手动部署

```bash
# 构建网站
hugo --minify

# 部署到GitHub Pages
gh-pages -d public
```

## 📊 网站统计

- **页面数量**: 20+ 个技能和项目展示页面
- **内容分类**: 4个主要分类（技能、算法、项目、笔记）
- **技术覆盖**: 前端、后端、AI/ML、工具等多个领域
- **更新频率**: 持续更新学习笔记和项目经验

## 🤝 贡献

欢迎提出建议和改进意见！

1. Fork 这个仓库
2. 创建你的特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交你的更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 打开一个 Pull Request

## 📄 许可证

这个项目使用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

## 📞 联系方式

- **GitHub**: [hollis23](https://github.com/hollis23)
- **Email**: your-email@example.com
- **网站**: [https://hollis23.github.io](https://hollis23.github.io)

## 🙏 致谢

- [Hugo](https://gohugo.io/) - 优秀的静态站点生成器
- [PaperMod](https://github.com/adityatelange/hugo-PaperMod) - 简洁美观的Hugo主题
- [GitHub Pages](https://pages.github.com/) - 免费的静态网站托管服务

---

⭐ 如果这个项目对你有帮助，请给它一个星标！