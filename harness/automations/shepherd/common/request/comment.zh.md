> 本文是 [comment.md](comment.md) 的中文版，只供阅读，以英文版为准。实际评论必须使用英文版的格式和标题。

# Shepherd 评论的格式

看板已经显示正在运行什么、运行过什么、结果如何，所以评论不必重复这些内容。下面是三种情况的格式，使用英文。标题必须原样使用：看板靠第一种和最后一种的标题找到评论，并把人引过去。

## 需要人来决定

有人用 `/shepherd` 回答后，看板上的提示就会消失。如果更早的问题仍未解决，在新评论中再次列出。

```markdown
## Decision needed: <用一句话说明要决定什么>

**Recommendation**: <推荐哪个选项，以及主要理由>

| Option | Expected result | Cost |
| --- | --- | --- |
| <选项> | <结果> | <代价> |

**Evidence**: <起决定作用的事实，附 run 的链接>

**Until you answer**: <哪些继续，哪些等待>

Answer: `/shepherd <可以原样复制的回答>`
```

只有一个选项时省略表格。

## 有事需要告知，但不需要等待回答

例如请求受到的某个限制。看板不会把它显示为待办。如果同时还需要一个决定，就只写上一种评论，并在其中说明这件事。

```markdown
## For your information: <用一句话说明对方应该知道什么>

**Evidence**: <起决定作用的事实，附 run 的链接>

**What happens next**: <Shepherd 接下来做什么>
```

## 请求结束

```markdown
## Request finished: <用一句话写结论，包括目标是否达成>

| | Goal | Measured |
| --- | --- | --- |
| <指标> | <目标> | <实测> |

**What was achieved**: <保留的改动，以及 PR 链接>

**What was not**: <缺少什么及原因；没有则省略>

**What you can do**: <例如 review 并合并 PR；没有则省略>
```

有人直接提问时直接回答，不套用这些格式。场景可能要求结论中包含更多内容。
