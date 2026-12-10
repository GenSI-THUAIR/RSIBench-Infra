#!/bin/bash
# 功能：在agent起步源码中一次性应用固定recipe适配，之后允许正常优化源码。
# 参数：无。示例：cd /skyrl-workspace/SkyRL && bash prepare_recipe.sh
set -euo pipefail
cd /skyrl-workspace/SkyRL
if ! grep -Fxq '.agents/workdir/' .gitignore; then
    printf '\n# Recipe native build cache\n.agents/workdir/\n' >> .gitignore
fi
if test -f .recipe-adapter-applied; then
    exit 0
fi
git apply --check skyrl-recipe.patch
git apply skyrl-recipe.patch
printf '%s\n' 'skyrl-9719b4f7-grpo-recipe-v1' > .recipe-adapter-applied
