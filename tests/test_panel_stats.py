"""Render batch rows with the shipped panel and a small, offline DOM stub."""
import json
import shutil
import subprocess
import unittest
from pathlib import Path


PANEL = Path(__file__).resolve().parents[1] / 'film_worker/web/panel.js'
NODE = shutil.which('node')
RENDER = r"""
const fs = require('node:fs');
function element() {
  return {dataset: {}, children: [], append(...nodes) {this.children.push(...nodes)},
          addEventListener() {}, elements: {namedItem: element}};
}
const page = {document: {querySelector: element, querySelectorAll: () => [], createElement: element},
              window: {scrollTo() {}, addEventListener() {}}, location: {}, fetch: () => new Promise(() => {})};
require('node:vm').runInNewContext(fs.readFileSync(process.argv[1], 'utf8'), page);
function text(node) { return [node.textContent, ...node.children.map(text)].filter(Boolean).join('\n'); }
console.log(text(page.showBatchItem(JSON.parse(fs.readFileSync(0, 'utf8')))));
"""


@unittest.skipUnless(NODE, '需要本机 Node.js 运行工作台脚本')
class PanelStatsTests(unittest.TestCase):
    def render(self, **row):
        row.setdefault('source', r'D:\素材\样片.mp4')
        row.setdefault('state', 'done')
        return subprocess.check_output([NODE, '-e', RENDER, str(PANEL)], input=json.dumps(row),
                                       encoding='utf-8', timeout=10)

    def test_review_rounds_requests_and_contact_subsets(self):
        text = self.render(stats=dict(schema=1, calls=6, self_review_rounds=1, self_review_calls=4,
                                      self_review_format_retries=1, contact_frames=dict(risk=5, unknown=2, offscreen=3)))
        self.assertIn('视觉请求共 6 次', text)
        self.assertIn('只读自检 1 轮 · 自检分段请求 4 次 · 其中格式补发 1 次', text)
        self.assertIn('重点核对 5 帧接触风险（其中 2 帧无法判断是否入画） · 画外风险 3 帧（仅记录）', text)

    def test_unknown_counts_keep_verified_reuse_without_reporting_false_zeros(self):
        text = self.render(stats=dict(schema=1, previews=1, rendered_previews=0, reused_previews=2,
                                      unknown_previews=5, existing_final=3, unknown_final=4, calls=1,
                                      known_tokens=0, calls_without_usage=1, seconds={'preview': None}))
        self.assertIn('预览复用 2 帧 · 缺少预览统计 5 帧', text)
        self.assertIn('续渲沿用 3 帧 · 缺少正式渲染统计 4 帧', text)
        self.assertIn('1 次未返回用量', text)
        self.assertNotRegex(text, r'undefined|NaN| 0 (帧|Token|秒)|实渲')

    def test_partial_review_does_not_imply_all_risk_frames_were_checked(self):
        for checked in (0, 202, 904):
            text = self.render(state='failed', stats=dict(schema=1, self_review_checked_frames=checked,
                               self_review_total_frames=904, contact_frames=dict(risk=99)))
            self.assertIn(f'已核对 {checked}/904 帧', text)
            self.assertEqual('未覆盖全片' in text, checked < 904)
            self.assertEqual('全片共识别 99 帧接触风险' in text, checked < 904)

    def test_legacy_snapshot_and_scan_failure(self):
        text = self.render(state='reused', stats=dict(schema=1, previews=0, reused_previews=0, self_review_calls=2))
        self.assertIn('原制作记录', text)
        self.assertIn('自检分段请求 2 次', text)
        self.assertNotRegex(text, r'轮|预览|undefined')
        text = self.render(state='reused', stats=dict(schema=1, previews=0, reused_previews=0, seconds={}))
        self.assertIn('未取得原制作统计', text)
        self.assertNotIn('预览', text)
        text = self.render(state='failed', source='D:\\', error='无法扫描输入 D:\\，拒绝访问')
        self.assertIn('D:\\\n失败\n无法扫描输入 D:\\，拒绝访问', text)
