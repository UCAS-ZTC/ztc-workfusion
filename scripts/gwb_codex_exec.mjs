#!/usr/bin/env node
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

async function main() {
  const sep = process.argv.indexOf('--')
  if (sep < 0 || sep + 1 >= process.argv.length) {
    throw new Error('Usage: node gwb_codex_exec.mjs -- <codex.exe> [args...]')
  }
  const [codexExe, ...codexArgs] = process.argv.slice(sep + 1)
  const bridgeDir = (process.env.GWB_BRIDGE_DIR || '').trim()
  const baseUrl = (process.env.GWB_BASE_URL || 'http://127.0.0.1:8007/v1').trim()
  const modelId = (process.env.GWB_MODEL || 'gemini-neon-task').trim()
  const rawEffort = (process.env.GWB_EFFORT || '').trim()
  // Default Gemini `-task` models to high thinking unless caller explicitly specifies another level.
  const effort = rawEffort || (modelId.endsWith('-task') ? 'high' : undefined)
  const apiKey = (process.env.GWB_UPSTREAM_KEY || '').trim() || undefined
  if (!bridgeDir) {
    throw new Error('GWB_BRIDGE_DIR is required.')
  }

  const integrations = join(bridgeDir, 'integrations')
  const { openProvider } = await import(pathToFileURL(join(integrations, 'provider.mjs')).href)
  const { catalog, localURL, provider } = await import(pathToFileURL(join(integrations, 'catalog.mjs')).href)

  const url = localURL(baseUrl)
  const { models, unavailable } = await catalog(url, apiKey)
  if (unavailable.has(modelId)) {
    throw new Error(`${modelId}: no available account in Gemini-Web2API at ${url}.`)
  }
  const selected = models.find(m => m.id === modelId)
  if (!selected) {
    throw new Error(`Model '${modelId}' not found at ${url}. Available: ${models.map(m => m.id).join(', ') || '(none)'}`)
  }
  if (effort && selected.efforts.length && !selected.efforts.includes(effort)) {
    throw new Error(`Thinking level '${effort}' unsupported by '${modelId}'. Available: ${selected.efforts.join(', ')}`)
  }

  let gateway
  try {
    gateway = await openProvider(url, apiKey, models, { effort })
    const route = `{ name = "Gemini Web", base_url = "${gateway.base}", env_key = "GWB_RUN_TOKEN", wire_api = "responses" }`
    const providerArgs = [
      '-c', `model_providers.${provider}=${route}`,
      '-c', `model_provider=${provider}`,
      '-m', modelId,
    ]
    if (effort) providerArgs.push('-c', `model_reasoning_effort=${JSON.stringify(effort)}`)
    if (selected.contextWindow) providerArgs.push('-c', `model_context_window=${selected.contextWindow}`)

    // Place provider overrides AFTER `exec` (and `resume` when present) so `--ignore-user-config` never drops them.
    let insertAt = 0
    if (codexArgs[0] === 'exec') {
      insertAt = codexArgs[1] === 'resume' ? 2 : 1
    }
    const mergedArgs = [...codexArgs.slice(0, insertAt), ...providerArgs, ...codexArgs.slice(insertAt)]

    const childEnv = { ...process.env }
    delete childEnv.GWB_UPSTREAM_KEY
    delete childEnv.GEMINI_WEB_API_KEY
    delete childEnv.GEMINI_WEB_FALLBACK_API_KEY
    delete childEnv.OPENAI_API_KEY
    delete childEnv.CODEX_API_KEY
    delete childEnv.OPENAI_BASE_URL
    childEnv.GWB_RUN_TOKEN = gateway.token

    const child = spawn(codexExe, mergedArgs, {
      stdio: 'inherit',
      env: childEnv,
      windowsHide: true,
    })
    const onSig = sig => {
      try { child.kill(sig) } catch {}
    }
    process.once('SIGTERM', () => onSig('SIGTERM'))
    process.once('SIGINT', () => onSig('SIGINT'))
    const [code, signal] = await once(child, 'exit')
    process.exitCode = code ?? (signal === 'SIGINT' ? 130 : 1)
  } finally {
    gateway?.close()
  }
}

main().catch(err => {
  console.error(`[gwb_codex_exec] ${err?.message || err}`)
  process.exitCode = 1
})
