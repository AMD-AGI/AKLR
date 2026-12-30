const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const PROGRESS = path.resolve(__dirname, '../../automations/shepherd/common/worker');
const {ProgressPublisher} = require(path.join(PROGRESS, 'publisher.cjs'));
const SHEPHERD = path.join(PROGRESS, '../..');

// Runs the command in an empty workspace. `saved` holds what each uploaded artifact contained, `calls` the order.
async function run(t, command, options = {}) {
  const {attempt = 1, issue = '42', minutes = 1, minInterval = 0, dashboardDelay = 0, sdk = {}, dispatch = async () => {}} = options;
  const workspace = fs.mkdtempSync(path.join(os.tmpdir(), 'shepherd-'));
  const original = process.cwd();
  process.chdir(workspace);
  t.after(() => fs.rmSync(workspace, {recursive: true}));
  const calls = [];
  const saved = {};
  const messages = [];
  const artifacts = {
    uploadArtifact: async (name, files, root) => {
      calls.push(name);
      saved[name] = Object.fromEntries(files.map(file => [path.relative(root, file), fs.readFileSync(file, 'utf8')]));
    },
    ...sdk,
  };
  const createWorkflowDispatch = async ({workflow_id, ref, inputs}) => {
    calls.push(`${workflow_id} ${ref} ${inputs.issue}`);
    await dispatch();
  };
  try {
    await new ProgressPublisher({
      github: {rest: {actions: {createWorkflowDispatch}}},
      context: {runAttempt: attempt, repo: {owner: 'o', repo: 'r'}},
      core: {warning: text => messages.push(['warning', text]), setFailed: text => messages.push(['failed', text])},
    }, {artifacts, group: '0', issue, minutes, minInterval, dashboardDelay}).run(command);
  } finally {
    process.chdir(original);
  }
  return {calls, saved, messages};
}

const report = name => `echo ${name} >> "$SHEPHERD_RESULTS/progress.jsonl"`;
const REFRESH = 'shepherd-dashboard.yml main 42';

test('each change is saved and then announced while the script runs', async t => {
  const {calls, saved, messages} = await run(t, `${report('one')}; sleep 0.5; ${report('two')}; sleep 0.5`);
  assert.deepEqual(calls, ['snapshot-0-1-1', REFRESH, 'snapshot-0-1-2', REFRESH]);
  assert.equal(saved['snapshot-0-1-1']['progress.jsonl'], 'one\n');
  assert.equal(saved['snapshot-0-1-2']['progress.jsonl'], 'one\ntwo\n');
  assert.deepEqual(messages, []);
});

test('changes within one interval are published together, the last ones when the script ends', async t => {
  const {calls, saved} = await run(t,
    `${report('one')}; sleep 0.5; ${report('two')}; sleep 0.1; ${report('three')}; sleep 0.1`, {minInterval: 60_000});
  assert.deepEqual(calls, ['snapshot-0-1-1', REFRESH, 'snapshot-0-1-2', REFRESH]);
  assert.equal(saved['snapshot-0-1-2']['progress.jsonl'], 'one\ntwo\nthree\n');
});

test('while a refresh waits to draw, changes are saved without asking for another', async t => {
  const {calls} = await run(t, `${report('one')}; sleep 0.5; ${report('two')}; sleep 0.5`, {dashboardDelay: 60_000});
  assert.deepEqual(calls, ['snapshot-0-1-1', REFRESH, 'snapshot-0-1-2']);
});

test('a long job publishes less often, to stay below the number of artifacts a job may have', () => {
  const interval = minutes => new ProgressPublisher({}, {minutes}).interval;
  assert.equal(interval('50'), 30_000);
  assert.equal(interval('1440'), 216_000);
});

test('a script reports, and what it saved survives the loss of the script', async t => {
  const {saved} = await run(t,
    `PYTHONPATH="${SHEPHERD}" python3 -c "
import os
from pathlib import Path
from common.worker.reporter import ProgressReporter, replace_file
ProgressReporter().stage('gemm-a', 'benchmarking')
replace_file(Path(os.environ['SHEPHERD_RESULTS'], 'kept/gemm-a.json'), 'round 7')
ProgressReporter().publish('gemm-a')"; kill -9 $$`);
  const snapshot = Object.values(saved).at(-1);
  assert.equal(snapshot['kept/gemm-a.json'], 'round 7');
  const [stage] = snapshot['progress.jsonl'].trim().split('\n').map(JSON.parse);
  assert.ok(stage.at);
  assert.deepEqual([stage.target, stage.stage], ['gemm-a', 'benchmarking']);
});

test('a rerun continues from the newest snapshot of its group', async t => {
  const names = ['snapshot-0-1-9', 'snapshot-0-1-10', 'snapshot-0-1-final', 'snapshot-0-2-2', 'snapshot-0-2-10',
    'snapshot-00-9-9', 'snapshot-1-3-1', 'plan'];
  const sdk = {
    listArtifacts: async () => ({artifacts: names.map((name, id) => ({name, id}))}),
    downloadArtifact: async (id, options) => {
      fs.mkdirSync(options.path, {recursive: true});
      fs.writeFileSync(path.join(options.path, 'progress.jsonl'), `${names[id]}\n`);
    },
  };
  const {calls, saved} = await run(t, report('new'), {attempt: 3, sdk});
  assert.deepEqual(calls, ['snapshot-0-3-1', REFRESH]);
  assert.equal(saved['snapshot-0-3-1']['progress.jsonl'], 'snapshot-0-2-10\nnew\n');
  assert.deepEqual((await run(t, 'true', {attempt: 3, sdk})).calls, []);
});

test('an interrupted restore leaves no results that would replace the complete ones', async t => {
  let results;
  const sdk = {
    listArtifacts: async () => ({artifacts: [{name: 'snapshot-0-1-final', id: 1}]}),
    downloadArtifact: async (id, options) => {
      results = path.resolve('results');
      fs.mkdirSync(options.path, {recursive: true});
      fs.writeFileSync(path.join(options.path, 'a.json'), 'partial');
      throw new Error('connection lost');
    },
  };
  await assert.rejects(run(t, 'true', {attempt: 2, sdk}), /connection lost/);
  assert.ok(!fs.existsSync(results));
});

test('a failed publication is tried again while the script runs', async t => {
  let failures = 1;
  const saved = [];
  const sdk = {uploadArtifact: async name => {
    if (failures-- > 0) throw new Error('offline');
    saved.push([name, fs.existsSync('done')]);
  }};
  await run(t, `${report('one')}; sleep 0.5; touch done`, {sdk});
  assert.deepEqual(saved, [['snapshot-0-1-2', false]]);
});

test('nothing is announced without an issue or before the progress is saved', async t => {
  assert.deepEqual((await run(t, report('one'), {issue: ''})).calls, ['snapshot-0-1-1']);
  const offline = {uploadArtifact: async () => { throw new Error('offline'); }};
  const {calls, messages} = await run(t, report('one'), {sdk: offline});
  assert.deepEqual(calls, []);
  assert.ok(messages.length && messages.every(([kind]) => kind === 'warning'));
});

test('only the script fails the step', async t => {
  assert.deepEqual((await run(t, 'exit 3')).messages, [['failed', "The Worker's script ended with 3"]]);
  const dispatch = async () => { throw new Error('refused'); };
  assert.deepEqual((await run(t, report('one'), {dispatch})).messages,
    [['warning', 'Progress was not published: refused']]);
});

test('the script does not inherit the credentials of the action', async t => {
  Object.assign(process.env, {ACTIONS_RUNTIME_TOKEN: 'secret', 'INPUT_GITHUB-TOKEN': 'secret', KEPT: 'yes'});
  t.after(() => ['ACTIONS_RUNTIME_TOKEN', 'INPUT_GITHUB-TOKEN', 'KEPT'].forEach(name => delete process.env[name]));
  assert.deepEqual((await run(t, '[ "$KEPT" = yes ] && ! env | grep secret')).messages, []);
});

test('a script that exceeds its time fails the step, and its children end', async t => {
  const marker = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'shepherd-')), 'late');
  const {messages} = await run(t, `(sleep 2; touch ${marker}) & wait`, {minutes: 0.01});
  assert.deepEqual(messages, [['failed', "The Worker's script exceeded 0.01 minutes"]]);
  await new Promise(resolve => setTimeout(resolve, 2000));
  assert.ok(!fs.existsSync(marker));
});
