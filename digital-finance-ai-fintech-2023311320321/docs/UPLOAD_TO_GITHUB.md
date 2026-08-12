# GitHub 上传操作（Windows / PyCharm Terminal）

目标仓库：

`https://github.com/pekey999/digital-finance-ai-fintech-2023311320321`

远程地址：

`https://github.com/pekey999/digital-finance-ai-fintech-2023311320321.git`

## 1. 解压仓库

把本项目文件夹放到一个固定位置，例如：

`E:\大三下\数字金融\作业\digital-finance-ai-fintech-2023311320321`

不要把 ZIP 文件本身上传；要进入解压后的仓库根目录再执行 Git 命令。

## 2. 在 PyCharm 打开仓库根目录

PyCharm -> File -> Open -> 选择 `digital-finance-ai-fintech-2023311320321`。

打开底部 Terminal，先执行：

```powershell
git --version
```

若能看到版本号即可继续；若提示找不到 git，需要先安装 Git for Windows。

## 3. 第一次提交

确认终端当前目录就是仓库根目录。若不是，执行：

```powershell
cd "E:\大三下\数字金融\作业\digital-finance-ai-fintech-2023311320321"
```

然后逐条运行：

```powershell
git init -b main
git status
git add .
git status
git commit -m "Initial course project submission"
git remote add origin https://github.com/pekey999/digital-finance-ai-fintech-2023311320321.git
git remote -v
git push -u origin main
```

第一次 `git push` 时，Windows 上较新的 Git for Windows 通常会通过 Git Credential Manager 打开浏览器，让你登录 GitHub 并授权。完成浏览器登录后回到终端等待 push 完成。

## 4. 若 commit 报“Please tell me who you are”

执行以下两条，其中邮箱替换成你 GitHub 账号使用的邮箱：

```powershell
git config --global user.name "甘培琪"
git config --global user.email "你的GitHub邮箱"
```

然后重新：

```powershell
git commit -m "Initial course project submission"
git push -u origin main
```

## 5. 上传成功后的检查

刷新 GitHub 页面，应能在仓库首页看到：

- `README.md`
- `requirements.txt`
- `requirements-qlora.txt`
- `src/`
- `data/`
- `outputs/`
- `notebooks/`
- `docs/`

同时 README 应直接显示项目说明，而不是 Quick setup 页面。

## 6. 后续补文件

把新文件复制到本地仓库对应目录后：

```powershell
git status
git add .
git commit -m "Add supplementary course files"
git push
```

## 7. 不要上传的内容

- 真实 API Key；
- `.env`；
- AutoDL模型权重和checkpoint；
- 大体积年报PDF；
- 旧版本、临时文件、重复Notebook；
- 本机缓存和运行日志。

这些内容已通过 `.gitignore` 尽量排除，但 push 前仍建议先看一次 `git status`。
