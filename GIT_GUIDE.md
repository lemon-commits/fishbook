# 🐟 FishBook 项目推送到 GitHub 全流程指南

本文档记录了将 fishbook 项目从本地推送到 GitHub 的完整过程，附有每条命令的解释，帮助你熟悉 Git 工作流。

---

## 前置条件

| 条件 | 说明 |
|------|------|
| Git | 已随 Git Bash 安装 |
| GitHub CLI (`gh`) | 通过 `winget install GitHub.cli` 安装 |
| 代理 | 梯子端口 `127.0.0.1:7897` |

---

## 第一步：初始化本地 Git 仓库

项目原本只是一个普通文件夹，没有版本控制。首先把它变成一个 Git 仓库：

```bash
cd d:/Book/202603-202606/fishbook   # 进入项目目录
git init                              # 初始化 Git 仓库
```

**解释：**
- `git init` 会在当前目录下创建一个隐藏的 `.git` 文件夹，Git 用它来跟踪所有文件的变更历史。此时项目变成了一个"仓库（repository）"，但还没有任何文件被记录。

---

## 第二步：编写 .gitignore 文件

不是所有文件都需要上传。`.gitignore` 告诉 Git **忽略哪些文件**，避免把临时文件、本地配置、缓存等上传到远程仓库。

```gitignore
# IDE（编辑器配置文件，别人不需要）
.idea/
.vscode/

# Python 运行时垃圾文件
__pycache__/
*.py[cod]
*$py.class
*.so
*.egg-info/
dist/
build/
*.egg

# 虚拟环境（太大，且别人可以自己装）
venv/
.venv/
env/

# 操作系统垃圾文件
.DS_Store
Thumbs.db
```

**解释：**
- `.idea/` 和 `.vscode/` 是你本地 IDE（PyCharm / VS Code）的配置，每个人设置不同，不应上传
- `__pycache__/` 是 Python 自动生成的字节码缓存，没有意义
- `venv/` 是 Python 虚拟环境，通常几百 MB，其他人通过 `requirements.txt` 自己安装即可
- `*.py[cod]` 匹配 `.pyc`、`.pyo`、`.pyd` 等编译产物

---

## 第三步：暂存文件并提交

```bash
git add -A          # 将所有文件加入暂存区
git status          # 查看哪些文件将被提交
```

**解释：**
- `git add -A` — 把所有新增、修改、删除的文件加入"暂存区（staging area）"。Git 的工作分三层：

```
工作目录（你的文件）
    ↓  git add
暂存区（准备提交的快照）
    ↓  git commit
本地仓库（永久记录）
```

- `git status` — 查看当前状态，红色=未暂存，绿色=已暂存

确认无误后，创建第一个提交：

```bash
git commit -m "Initial commit: Deep Learning from Scratch (fishbook) project"
```

**解释：**
- `git commit` — 把暂存区的所有内容拍一张"快照"，永久记录到仓库中
- `-m "..."` — 附带一条提交信息（commit message），说明这次做了什么
- 每次 `commit` 都有一个唯一的哈希值（如 `10a82d9`），用来追溯历史

---

## 第四步：配置代理（国内环境）

由于国内网络环境，直连 GitHub 会超时。需要让 Git 和 GitHub CLI 走代理：

```bash
# 为 Git 设置全局代理（所有仓库生效）
git config --global http.proxy "http://127.0.0.1:7897"
git config --global https.proxy "http://127.0.0.1:7897"

# 为当前终端会话设置环境变量（gh CLI 需要）
export HTTP_PROXY="http://127.0.0.1:7897"
export HTTPS_PROXY="http://127.0.0.1:7897"
```

**解释：**
- `--global` — 全局配置，写入 `~/.gitconfig`，所有项目通用。去掉 `--global` 则只对当前项目生效
- `export` — 设置 shell 环境变量，关闭终端后失效。`gh` CLI 依赖这些变量来走代理
- 端口 `7897` 是你的梯子（Clash/V2Ray 等）的 HTTP 代理端口

---

## 第五步：登录 GitHub

```bash
gh auth login --hostname github.com --git-protocol https --web
```

**解释：**
- `gh` 是 GitHub CLI 工具，可以在终端里操作 GitHub（创建仓库、管理 PR、Issue 等）
- `--git-protocol https` — 推送代码时使用 HTTPS 协议（备选：SSH）
- `--web` — 通过浏览器完成 OAuth 认证，避免手动粘贴 Token

执行后终端会显示：
```
First copy your one-time code: 7FBA-532A
Open this URL: https://github.com/login/device
```

在浏览器打开链接，输入验证码，授权即可。

---

## 第六步：创建远程仓库并推送

```bash
gh repo create fishbook \
  --source "d:/Book/202603-202606/fishbook" \
  --public \
  --push \
  --remote origin
```

**各参数解释：**

| 参数 | 含义 |
|------|------|
| `fishbook` | 仓库名称，会创建为 `github.com/你的用户名/fishbook` |
| `--source` | 指定本地项目路径 |
| `--public` | 公开仓库（`--private` 则只有你和协作者可见） |
| `--push` | 创建后立即推送代码（省去手动 `git push`） |
| `--remote origin` | 给远程仓库起名叫 `origin`（约定俗成的名称） |

**这一步实际上等价于手动执行：**

```bash
git remote add origin https://github.com/lemon-commits/fishbook.git
git branch -M master
git push -u origin master
```

逐句解释：
- `git remote add origin <URL>` — 添加一个名为 `origin` 的"远程仓库地址"。`origin` 是约定俗成的名字，代表"源头"
- `git branch -M master` — 将当前分支重命名为 `master`（`-M` 是强制重命名）
- `git push -u origin master` — 把本地的 `master` 分支推送到远程的 `origin` 仓库。`-u` 是 `--set-upstream` 的缩写，建立"追踪关系"——之后只需 `git push` 即可，无需每次指定远程和分支

---

## 结果

```
https://github.com/lemon-commits/fishbook
```

60 个文件成功推送到 GitHub，项目已公开可见。

⚠️ `dataset/mnist.pkl`（约 52MB）超过了 GitHub 推荐的 50MB 上限，目前推送成功，但如果以后需要频繁更新大文件，建议用 Git LFS 管理。

---

## 日常使用流程速查

以后修改代码后，只需三步：

```bash
# 1. 暂存修改
git add -A

# 2. 本地提交（附上有意义的说明）
git commit -m "修复了 xxx 的 bug"

# 3. 推送到 GitHub
git push
```

由于首次推送时用了 `-u`，之后直接 `git push` 即可。

---

## 常用命令速查表

| 命令 | 作用 |
|------|------|
| `git status` | 查看当前改了哪些文件 |
| `git diff` | 查看具体改了什么内容 |
| `git log --oneline` | 查看提交历史（简洁模式） |
| `git pull` | 从远程拉取最新代码 |
| `git clone <URL>` | 克隆一个远程仓库到本地 |
| `git branch` | 查看所有分支 |
| `git checkout -b <name>` | 创建并切换到新分支 |
| `git merge <branch>` | 将指定分支合并到当前分支 |
| `git reset --hard HEAD~1` | 撤销最近一次提交（慎用） |
| `git remote -v` | 查看远程仓库地址 |

---

## Git 工作流总结图

```
┌──────────────┐     git add      ┌──────────────┐    git commit    ┌──────────────┐
│   工作目录    │ ───────────────→ │    暂存区    │ ───────────────→ │   本地仓库    │
│  (你的文件)   │                  │  (Staging)   │                  │  (.git/)     │
└──────────────┘                  └──────────────┘                  └──────┬───────┘
                                                                           │
                                                                     git push
                                                                           │
                                                                    ┌──────▼───────┐
                                                                    │   远程仓库    │
                                                                    │  (GitHub)    │
                                                                    └──────────────┘
```

这就是本次操作的全过程。掌握了这些，你就已经会使用 Git 的基本工作流了 🎉
