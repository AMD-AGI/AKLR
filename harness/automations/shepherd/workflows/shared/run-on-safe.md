---
safe-outputs:
  dispatch-workflow:
    workflows: [run-on-safe]
    target-ref: main
    max: 32
  jobs:
    cancel-safe-workload:
      description: >-
        Cancel a stuck or failed run-on-safe workload on Primus-SaFE, and its run, after checking that the
        workload is exactly shepherd-<run_id>-<attempt> in an allowed workspace.
      runs-on: aklr-shepherd
      if: needs.detection.outputs.detection_conclusion == 'success'
      permissions:
        contents: read
      max: 32
      inputs:
        workload_id: {description: "The workload's id on Primus-SaFE.", required: true, type: string}
        run_id: {description: "Its run of run-on-safe.", required: true, type: string}
        attempt: {description: "Its run attempt, a whole number.", required: true, type: string}
        reason: {description: "Why, in a few words: Pending more than 6 hours, Failed, Evicted.", required: false, type: string}
      steps:
        - name: Start from an empty workspace
          run: find "$GITHUB_WORKSPACE" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
        - uses: actions/checkout@v7.0.1
          with:
            ref: main
            persist-credentials: false
        - id: app
          uses: actions/create-github-app-token@v3.3.0
          with:
            client-id: ${{ vars.SHEPHERD_APP_ID }}
            private-key: ${{ secrets.SHEPHERD_APP_PRIVATE_KEY }}
            owner: ${{ github.repository_owner }}
            repositories: ${{ github.event.repository.name }}
            permission-actions: write
        - name: Cancel Safe workloads
          env:
            PYTHONDONTWRITEBYTECODE: '1'
            GH_TOKEN: ${{ steps.app.outputs.token }}
            ISSUE: ${{ github.event.issue.number || inputs.item_number || inputs.running_issue || inputs.resume_issue }}
            SAFE_API_KEY: ${{ secrets.SHEPHERD_SAFE_API_KEY }}
            SHEPHERD_SAFE_CA: ${{ vars.SHEPHERD_SAFE_CA }}
          run: >-
            python3 -I harness/automations/shepherd/scripts/safe/launcher.py cancel
            --config harness/automations/shepherd/workflows/shared/safe-mcp.md
---
