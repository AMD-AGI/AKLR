> 本文是 [diagnose-stops.md](diagnose-stops.md) 正文的中文版，只供阅读。Agent 读的是英文版，两者不一致时以英文版为准。工作流配置（frontmatter）只在英文版里。

# 诊断停止原因

查明 ${{ github.repository }} 的自动化为什么停止，以及下一次 run 是否会以同样方式停止。如果会，提出能防止它的改动。完整阅读 `harness/skills/diagnose-stops/SKILL.md` 并照做。

- 请求：`${{ inputs.issue }}`（为空：失败的 run 不属于任何单个请求）
- 问题：`${{ inputs.question }}`
- 失败的 run：`${{ github.event.workflow_run.id }}`（为空：由人启动）

三者都没有时，处理最近 24 小时内自动化在 `main` 上失败的 run。

- 你在请求之外工作：不启动、不停止、不重跑任何东西。
- 各 Shepherd 和其他 gh-aw 工作流的日志用 `agentic-workflows` 工具查看，其余的看 job 日志。
- 原因在哪里，就可以改哪里，`.github/` 以外的任何文件都可以：是否合并由人决定。`.github/` 里只能改 `compile_workflows.sh` 生成的 workflow，即 `.github/workflows/*.yml`：改了那里其他内容的 PR 会被拒绝，需要人在那里改什么，写在 PR 里。原因在上游或机器上时，报告需要什么改动。
- PR 先写最需要留意的内容：被修改的验收或测量规则，权限或 secret，`aklr/core/runtime/` 下的文件。最后一项，代码所有者允许为修复而修改。
- 修改了工作流源文件时，运行 `harness/automations/shepherd/compile_workflows.sh`。无法运行时，在 PR 中说明需要由人运行。
- 针对同一原因的 Issue，标题带前缀 `[shepherd-diagnose]`。
- 报告只发一次：有请求时用 `add_comment` 发到该请求的 Issue，没有请求时用 `create_issue`。没有可报告的内容时调用 `noop`。
