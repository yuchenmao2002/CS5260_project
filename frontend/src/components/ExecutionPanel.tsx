import { useMemo, useState } from 'react'
import type { ExecutionTrace, TraceEvent } from '../types'

interface ExecutionPanelProps {
  trace: ExecutionTrace | null | undefined
  historicalEvents?: TraceEvent[]
}

function classifyStatus(trace: ExecutionTrace | null | undefined, events: TraceEvent[]): string {
  if (!trace && !events.length) return 'Idle'
  const status = (trace?.status || '').toLowerCase()
  if (status === 'failed' || events.some((e) => e.event_type === 'turn_failed')) return 'Failed'
  if (status === 'running') return 'Running'
  const toolEnds = events.filter((e) => e.event_type === 'tool_completed' || e.event_type === 'tool_failed')
  if (!toolEnds.length) return 'Success'
  const failed = toolEnds.filter((e) => e.event_type === 'tool_failed' || ['unavailable', 'error', 'failed'].includes(String(e.status || '')))
  const noResults = toolEnds.filter((e) => ['no_results', 'empty'].includes(String(e.result_status || e.status || '')))
  const needsInput = toolEnds.some((e) => ['needs_input', 'clarification'].includes(String(e.result_status || e.status || '')))
  if (needsInput) return 'Needs Input'
  if (failed.length && failed.length < toolEnds.length) return 'Partial Success'
  if (failed.length === toolEnds.length) {
    if (failed.every((e) => String(e.result_status || e.status) === 'unavailable')) return 'Unavailable'
    return 'Failed'
  }
  if (noResults.length === toolEnds.length) return 'No Results'
  return 'Success'
}

function sourceLabel(event: TraceEvent): string {
  const raw = String(event.quote_source || event.provider || '').toLowerCase()
  if (raw.includes('mock')) return 'Mock'
  if (raw.includes('replay')) return 'Replay'
  if (raw.includes('live')) return 'Live'
  if (raw.includes('historical') || raw.includes('history')) return 'Historical Reference'
  if (raw.includes('unavailable')) return 'Unavailable'
  if (!raw) return '—'
  return String(event.quote_source || event.provider)
}

type TimelineItem =
  | { kind: 'reason'; event: TraceEvent; key: string }
  | { kind: 'batch'; events: TraceEvent[]; key: string }
  | { kind: 'final'; event: TraceEvent; key: string }

function buildTimeline(events: TraceEvent[]): TimelineItem[] {
  const items: TimelineItem[] = []
  let i = 0
  while (i < events.length) {
    const event = events[i]
    if (event.event_type === 'llm_started' || event.event_type === 'llm_completed') {
      if (event.event_type === 'llm_completed' || (event.scope || 'top') === 'top') {
        items.push({ kind: 'reason', event, key: `reason-${i}` })
      }
      i += 1
      continue
    }
    if (event.event_type === 'tool_batch_started') {
      const batch: TraceEvent[] = []
      i += 1
      while (i < events.length && events[i].event_type !== 'tool_batch_completed') {
        if (events[i].event_type === 'tool_completed' || events[i].event_type === 'tool_failed' || events[i].event_type === 'tool_started') {
          if (events[i].event_type !== 'tool_started') batch.push(events[i])
        }
        i += 1
      }
      if (i < events.length && events[i].event_type === 'tool_batch_completed') i += 1
      items.push({ kind: 'batch', events: batch, key: `batch-${i}` })
      continue
    }
    if (event.event_type === 'tool_completed' || event.event_type === 'tool_failed') {
      items.push({ kind: 'batch', events: [event], key: `tool-${i}` })
      i += 1
      continue
    }
    if (event.event_type === 'turn_completed' || event.event_type === 'turn_failed') {
      items.push({ kind: 'final', event, key: `final-${i}` })
    }
    i += 1
  }
  return items
}

export function ExecutionPanel({ trace, historicalEvents }: ExecutionPanelProps) {
  const [open, setOpen] = useState(false)
  const [expanded, setExpanded] = useState<Record<string, boolean>>({})

  const events = useMemo(() => {
    if (trace?.events?.length) return trace.events
    return historicalEvents || []
  }, [trace, historicalEvents])

  const timeline = useMemo(() => buildTimeline(events), [events])
  const status = classifyStatus(trace, events)
  const llmCalls = trace?.llm_calls ?? events.filter((e) => e.event_type === 'llm_completed' && (e.scope || 'top') === 'top').length
  const internalLlm = trace?.internal_llm_calls ?? events.filter((e) => e.event_type === 'llm_completed' && e.scope === 'internal').length
  const toolCalls = trace?.tool_calls ?? events.filter((e) => e.event_type === 'tool_completed' || e.event_type === 'tool_failed').length
  const toolBatches = trace?.tool_batches ?? events.filter((e) => e.event_type === 'tool_batch_started').length
  const duration = trace?.duration_ms
  const tokenEvents = events.filter((e) => e.event_type === 'llm_completed')
  const knownTokens = tokenEvents.some((e) => e.input_tokens != null || e.output_tokens != null)
  const inputTokens = tokenEvents.reduce((sum, e) => sum + (Number(e.input_tokens) || 0), 0)
  const outputTokens = tokenEvents.reduce((sum, e) => sum + (Number(e.output_tokens) || 0), 0)

  if (!events.length && !trace) {
    return (
      <div className="execution-panel collapsed">
        <button type="button" className="execution-toggle" onClick={() => setOpen((v) => !v)}>
          Agent Execution {open ? '▾' : '▸'}
        </button>
        {open ? <p className="trip-note">本轮尚无执行记录。</p> : null}
      </div>
    )
  }

  return (
    <div className={`execution-panel ${open ? 'open' : 'collapsed'}`}>
      <button type="button" className="execution-toggle" onClick={() => setOpen((v) => !v)}>
        Agent Execution · {status} {open ? '▾' : '▸'}
      </button>
      {open ? (
        <div className="execution-body">
          <div className="execution-overview">
            <span>状态：{status}</span>
            <span>耗时：{duration != null ? `${duration} ms` : '—'}</span>
            <span>顶层 LLM：{llmCalls}</span>
            <span>内部 LLM：{internalLlm}</span>
            <span>工具：{toolCalls}</span>
            <span>批次：{toolBatches}</span>
            <span>
              Token：
              {knownTokens ? `${inputTokens} in / ${outputTokens} out` : '未知'}
            </span>
          </div>
          <ol className="execution-timeline">
            {timeline.map((item) => {
              if (item.kind === 'reason') {
                return (
                  <li key={item.key}>
                    <strong>Reason</strong>
                    {item.event.duration_ms != null ? ` · ${item.event.duration_ms} ms` : ''}
                    {item.event.tool_call_count ? ` · ${item.event.tool_call_count} tool call(s)` : ''}
                  </li>
                )
              }
              if (item.kind === 'final') {
                return (
                  <li key={item.key}>
                    <strong>Final Response</strong>
                    {item.event.duration_ms != null ? ` · turn ${item.event.duration_ms} ms` : ''}
                  </li>
                )
              }
              return (
                <li key={item.key} className="execution-batch">
                  <div className="execution-batch-label">
                    {item.events.length > 1 ? '并行工具批次' : '工具'}
                  </div>
                  <ul>
                    {item.events.map((tool) => {
                      const key = tool.tool_call_id || `${tool.tool_name}-${tool.timestamp}`
                      const isOpen = !!expanded[key]
                      return (
                        <li key={key}>
                          <button
                            type="button"
                            className="execution-tool-toggle"
                            onClick={() => setExpanded((prev) => ({ ...prev, [key]: !prev[key] }))}
                          >
                            {tool.tool_name || 'tool'} · {tool.result_status || tool.status || '—'}{' '}
                            {isOpen ? '▾' : '▸'}
                          </button>
                          {isOpen ? (
                            <div className="execution-tool-detail">
                              <div>参数：{JSON.stringify(tool.effective_arguments || {}, null, 0)}</div>
                              <div>数据源：{sourceLabel(tool)}</div>
                              <div>结果数：{tool.result_count ?? '—'}</div>
                              <div>耗时：{tool.duration_ms != null ? `${tool.duration_ms} ms` : '—'}</div>
                              {tool.error_code ? <div>原因：{String(tool.error_code)}</div> : null}
                            </div>
                          ) : null}
                        </li>
                      )
                    })}
                  </ul>
                </li>
              )
            })}
          </ol>
        </div>
      ) : null}
    </div>
  )
}
