# Hugo个人技能展示网站 - 技术架构文档

## 1. 架构设计

```mermaid
graph TD
  A[用户浏览器] --> B[GitHub Pages]
  B --> C[Hugo静态网站]
  D[开发者] --> E[本地Hugo开发环境]
  E --> F[GitHub仓库]
  F --> G[GitHub Actions]
  G --> B

  subgraph "前端层"
    C
  end

  subgraph "部署层"
    B
    G
  end

  subgraph "开发层"
    E
    F
  end
```

## 2. 技术描述

- 前端：Hugo静态站点生成器 + PaperMod主题 + Tailwind CSS
- 部署：GitHub Pages + GitHub Actions自动化部署
- 内容管理：Markdown文件 + Front Matter配置
- 版本控制：Git + GitHub

## 3. 路由定义

| 路由 | 用途 |
|------|------|
| / | 主页，展示个人技能和简介 |
| /skills/ | 技能分类页面 |
| /skills/[skill-name]/ | 具体技能详情页面 |
| /algorithms/ | 算法原理分类页面 |
| /algorithms/[category]/[algorithm]/ | 具体算法原理页面 |
| /projects/ | 项目实验分类页面 |
| /projects/[project-name]/ | 具体项目实验页面 |
| /notes/ | 个人笔记分类页面 |
| /notes/[category]/[note]/ | 具体笔记页面 |
| /tags/ | 标签页面 |
| /categories/ | 分类页面 |
| /about/ | 关于页面 |

## 4. 项目结构设计

### 4.1 Hugo项目目录结构

```
hugo-personal-website/
├── config.yaml                 # Hugo配置文件
├── content/                     # 内容目录
│   ├── _index.md               # 主页内容
│   ├── skills/                 # 技能展示
│   │   ├── _index.md
│   │   ├── image-classification.md
│   │   ├── image-segmentation.md
│   │   ├── object-detection.md
│   │   ├── change-detection.md
│   │   ├── large-language-models.md
│   │   ├── multimodal-models.md
│   │   ├── model-compression.md
│   │   └── model-deployment.md
│   ├── algorithms/             # 算法原理
│   │   ├── _index.md
│   │   ├── computer-vision/
│   │   ├── natural-language-processing/
│   │   └── machine-learning/
│   ├── projects/               # 项目实验
│   │   ├── _index.md
│   │   ├── cv-projects/
│   │   └── nlp-projects/
│   ├── notes/                  # 个人笔记
│   │   ├── _index.md
│   │   ├── daily-learning/
│   │   ├── paper-reading/
│   │   └── tech-insights/
│   └── about/
│       └── _index.md
├── static/                     # 静态资源
│   ├── images/
│   │   ├── skills/            # 技能相关图片
│   │   ├── projects/          # 项目相关图片
│   │   └── avatar.jpg         # 头像
│   ├── css/
│   └── js/
├── layouts/                    # 自定义布局
│   ├── _default/
│   ├── partials/
│   └── shortcodes/
├── themes/                     # 主题目录
│   └── PaperMod/
├── .github/
│   └── workflows/
│       └── deploy.yml         # GitHub Actions部署配置
└── README.md
```

### 4.2 配置文件示例

**config.yaml**
```yaml
baseURL: 'https://username.github.io/hugo-personal-website'
languageCode: 'zh-cn'
title: '个人技能展示网站'
theme: 'PaperMod'

params:
  author: '您的姓名'
  description: 'AI/ML工程师的个人技能展示网站'
  keywords: ['机器学习', '深度学习', '计算机视觉', '自然语言处理']
  
  homeInfoParams:
    Title: '欢迎来到我的技能展示网站'
    Content: '专注于AI/ML领域的技术研究与应用'
  
  socialIcons:
    - name: github
      url: 'https://github.com/username'
    - name: linkedin
      url: 'https://linkedin.com/in/username'

menu:
  main:
    - name: '首页'
      url: '/'
      weight: 10
    - name: '技能'
      url: '/skills/'
      weight: 20
    - name: '算法'
      url: '/algorithms/'
      weight: 30
    - name: '项目'
      url: '/projects/'
      weight: 40
    - name: '笔记'
      url: '/notes/'
      weight: 50
    - name: '关于'
      url: '/about/'
      weight: 60

taxonomies:
  tag: tags
  category: categories
  skill: skills
```

## 5. GitHub Actions部署配置

**.github/workflows/deploy.yml**
```yaml
name: Deploy Hugo site to Pages

on:
  push:
    branches: ["main"]
  workflow_dispatch:

permissions:
  contents: read
  pages: write
  id-token: write

concurrency:
  group: "pages"
  cancel-in-progress: false

defaults:
  run:
    shell: bash

jobs:
  build:
    runs-on: ubuntu-latest
    env:
      HUGO_VERSION: 0.120.0
    steps:
      - name: Install Hugo CLI
        run: |
          wget -O ${{ runner.temp }}/hugo.deb https://github.com/gohugoio/hugo/releases/download/v${HUGO_VERSION}/hugo_extended_${HUGO_VERSION}_linux-amd64.deb \
          && sudo dpkg -i ${{ runner.temp }}/hugo.deb
      - name: Install Dart Sass
        run: sudo snap install dart-sass
      - name: Checkout
        uses: actions/checkout@v4
        with:
          submodules: recursive
      - name: Setup Pages
        id: pages
        uses: actions/configure-pages@v3
      - name: Install Node.js dependencies
        run: "[[ -f package-lock.json || -f npm-shrinkwrap.json ]] && npm ci || true"
      - name: Build with Hugo
        env:
          HUGO_ENVIRONMENT: production
          HUGO_ENV: production
        run: |
          hugo \
            --minify \
            --baseURL "${{ steps.pages.outputs.base_url }}/"
      - name: Upload artifact
        uses: actions/upload-pages-artifact@v2
        with:
          path: ./public

  deploy:
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    runs-on: ubuntu-latest
    needs: build
    steps:
      - name: Deploy to GitHub Pages
        id: deployment
        uses: actions/deploy-pages@v2
```

## 6. 内容管理规范

### 6.1 Markdown Front Matter模板

**技能页面模板**
```yaml
---
title: "图像分类"
date: 2024-01-01
draft: false
categories: ["计算机视觉"]
tags: ["深度学习", "CNN", "分类"]
skills: ["图像分类"]
weight: 1
description: "深度学习在图像分类任务中的应用与实践"
cover:
    image: "/images/skills/image-classification.jpg"
    alt: "图像分类示意图"
---
```

**算法原理页面模板**
```yaml
---
title: "卷积神经网络原理"
date: 2024-01-01
draft: false
categories: ["深度学习"]
tags: ["CNN", "卷积", "神经网络"]
math: true
weight: 1
description: "详细解析卷积神经网络的工作原理和数学基础"
---
```

**项目实验页面模板**
```yaml
---
title: "图像分类项目实验"
date: 2024-01-01
draft: false
categories: ["项目实验"]
tags: ["ResNet", "PyTorch", "CIFAR-10"]
projectType: "计算机视觉"
weight: 1
description: "使用ResNet在CIFAR-10数据集上进行图像分类的完整实验流程"
cover:
    image: "/images/projects/image-classification-experiment.jpg"
---
```

**个人笔记页面模板**
```yaml
---
title: "深度学习优化技巧总结"
date: 2024-01-01
draft: false
categories: ["学习笔记"]
tags: ["优化", "深度学习", "技巧"]
noteType: "技术总结"
weight: 1
description: "深度学习模型训练中的常用优化技巧和经验总结"
---
```

## 7. 部署说明

### 7.1 本地开发环境搭建

1. 安装Hugo：`brew install hugo`（macOS）或从官网下载
2. 克隆项目：`git clone https://github.com/username/hugo-personal-website.git`
3. 安装主题：`git submodule add https://github.com/adityatelange/hugo-PaperMod.git themes/PaperMod`
4. 本地预览：`hugo server -D`

### 7.2 GitHub Pages部署步骤

1. 在GitHub创建仓库
2. 推送代码到main分支
3. 在仓库设置中启用GitHub Pages
4. 选择GitHub Actions作为部署源
5. 每次推送代码时自动触发部署

### 7.3 自定义域名配置（可选）

1. 在static目录下创建CNAME文件
2. 在DNS提供商处配置CNAME记录
3. 在GitHub仓库设置中配置自定义域名