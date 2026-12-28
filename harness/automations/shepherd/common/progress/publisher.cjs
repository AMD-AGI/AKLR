// Runs a Worker's script and publishes its results directory whenever the script reports progress. Every publication is
// a new artifact, `snapshot-<group>-<attempt>-<version>`, so nothing already saved is lost with the machine.
// Only the JavaScript Artifact SDK can upload while a step is running.
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {spawn} = require('node:child_process');

const DASHBOARD_WORKFLOW = 'shepherd-dashboard.yml';
const MIN_INTERVAL_MS = 30_000;
// A refresh waits this long before it draws, so that it shows every change until then. No other is asked for meanwhile.
const DASHBOARD_DELAY_MS = 300_000;
// GitHub allows 500 artifacts per job.
const MAX_SNAPSHOTS = 400;
// As long as later runs look for it: HISTORY_PERIOD in worker_run.py.
const RETENTION_DAYS = 65;
const TIMEOUT_EXIT_CODE = 124;

class ProgressPublisher {
  // `artifacts` is the client of the Artifact SDK.
  constructor({github, context, core}, {artifacts, group, issue, minutes, minInterval = MIN_INTERVAL_MS, dashboardDelay = DASHBOARD_DELAY_MS}) {
    Object.assign(this, {github, context, core, artifacts, group, issue, minutes, dashboardDelay});
    this.interval = Math.max(minInterval, minutes * 60_000 / MAX_SNAPSHOTS);
    this.results = path.resolve('results');
    this.log = path.join(this.results, 'progress.jsonl');
    this.version = 0;
    this.publishedSize = 0;
    this.lastStart = -Infinity;
    this.lastRefresh = -Infinity;
    this.timer = null;
    this.isRunning = false;
    this.queue = Promise.resolve();
  }

  // The script alone decides whether the step fails. A failed publication is a warning.
  async run(command) {
    await this.#restoreResults();
    fs.mkdirSync(this.results, {recursive: true});
    fs.appendFileSync(this.log, '');
    this.publishedSize = fs.statSync(this.log).size;
    this.isRunning = true;
    const watcher = fs.watch(this.log, () => this.#schedulePublication());
    try {
      const exit = await this.#execute(command);
      if (exit === TIMEOUT_EXIT_CODE) this.core.setFailed(`The Worker's script exceeded ${this.minutes} minutes`);
      else if (exit !== 0) this.core.setFailed(`The Worker's script ended with ${exit}`);
    } finally {
      this.isRunning = false;
      watcher.close();
      clearTimeout(this.timer);
      await this.#publish();
    }
  }

  // A rerun continues from the newest snapshot of the earlier attempts.
  async #restoreResults() {
    if (this.context.runAttempt === 1) return;
    const {artifacts} = await this.artifacts.listArtifacts();
    const newest = artifacts.filter(({name}) => name.startsWith(`snapshot-${this.group}-`))
      .sort((a, b) => a.name.localeCompare(b.name, 'en', {numeric: true})).at(-1);
    if (!newest) return;
    // Moved into place when it is complete: the job saves the results directory even when this fails.
    const incomplete = `${this.results}.incomplete`;
    await this.artifacts.downloadArtifact(newest.id, {path: incomplete});
    fs.renameSync(incomplete, this.results);
  }

  // Resolves to the script's exit code or signal. The script has a time limit of its own, because GitHub reports a job
  // that exceeds its limit as cancelled, as if a person had stopped it.
  #execute(command) {
    // The script does not get this action's credentials.
    const inherited = Object.entries(process.env).filter(([name]) => !/^(ACTIONS_|INPUT_)/.test(name));
    const env = {
      ...Object.fromEntries(inherited),
      SHEPHERD_RESULTS: this.results,
      SHEPHERD_EARLIER_CHECKPOINTS: path.resolve('checkpoints'),
    };
    const timeLimit = ['--kill-after=60', `${this.minutes}m`];
    const script = spawn('timeout', [...timeLimit, 'bash', '-eo', 'pipefail', '-c', command], {stdio: 'inherit', env});
    for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => script.kill(signal));
    return new Promise((resolve, reject) => {
      script.on('error', reject);
      script.on('close', (code, signal) => resolve(signal ?? code));
    });
  }

  // Changes within one interval are published together.
  #schedulePublication() {
    if (this.timer) return;
    const delay = Math.max(0, this.lastStart + this.interval - Date.now());
    this.timer = setTimeout(() => {
      this.timer = null;
      this.#publish();
    }, delay);
  }

  // Publications run one after the other.
  #publish() {
    this.lastStart = Date.now();
    this.queue = this.queue.then(() => this.#publishChange())
      .catch(error => {
        this.core.warning(`Progress was not published: ${error.message}`);
        if (this.isRunning) this.#schedulePublication();
      });
    return this.queue;
  }

  async #publishChange() {
    const {size} = fs.statSync(this.log);
    if (size === this.publishedSize) return;
    await this.#uploadSnapshot();
    this.publishedSize = size;
    if (this.issue) await this.#refreshDashboard();
  }

  async #uploadSnapshot() {
    // A copy, because the script keeps writing. reporter.py renames its .tmp files when they are complete.
    const snapshot = fs.mkdtempSync(path.join(os.tmpdir(), 'shepherd-snapshot-'));
    try {
      fs.cpSync(this.results, snapshot, {recursive: true, filter: file => !file.endsWith('.tmp')});
      const files = fs.readdirSync(snapshot, {recursive: true}).map(name => path.join(snapshot, name))
        .filter(file => fs.statSync(file).isFile());
      this.version += 1;
      const name = `snapshot-${this.group}-${this.context.runAttempt}-${this.version}`;
      await this.artifacts.uploadArtifact(name, files, snapshot, {retentionDays: RETENTION_DAYS});
    } finally {
      fs.rmSync(snapshot, {recursive: true});
    }
  }

  async #refreshDashboard() {
    if (Date.now() < this.lastRefresh + this.dashboardDelay) return;
    await this.github.rest.actions.createWorkflowDispatch({
      ...this.context.repo, workflow_id: DASHBOARD_WORKFLOW, ref: 'main',
      inputs: {issue: this.issue, delay: String(this.dashboardDelay / 1000)},
    });
    this.lastRefresh = Date.now();
  }
}

// The step of a campaign's worker job. actions/plan put the SDK beside the checkpoints.
async function publish({github, context, core}) {
  const {COMMAND: command, GROUP: group, ISSUE: issue, MINUTES: minutes} = process.env;
  const {DefaultArtifactClient} = require(path.resolve('artifact-sdk.cjs'));
  const artifacts = new DefaultArtifactClient();
  await new ProgressPublisher({github, context, core}, {artifacts, group, issue, minutes}).run(command);
}

module.exports = publish;
module.exports.ProgressPublisher = ProgressPublisher;
