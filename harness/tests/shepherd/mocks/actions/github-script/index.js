const {execFileSync} = require('node:child_process');
const {createRequire} = require('node:module');

const [owner, repo] = process.env.GITHUB_REPOSITORY.split('/');
const context = {runId: Number(process.env.GITHUB_RUN_ID), runAttempt: 1, repo: {owner, repo}};
const core = {
  warning: message => console.log(`::warning::${message}`),
  setFailed: message => { console.log(`::error::${message}`); process.exitCode = 1; },
};
const createWorkflowDispatch = async ({workflow_id, inputs}) =>
  execFileSync('gh', ['workflow', 'run', workflow_id, '--json'], {input: JSON.stringify(inputs)});
const github = {rest: {actions: {createWorkflowDispatch}}};
const AsyncFunction = (async () => {}).constructor;
const script = new AsyncFunction('github', 'context', 'core', 'require', process.env.INPUT_SCRIPT);
script(github, context, core, createRequire(`${process.cwd()}/`)).catch(error => core.setFailed(error.stack));
