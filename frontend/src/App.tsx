import { useState } from 'react'

interface FormData {
  screen_name: string
  followers_count: string
  friends_count: string
  statuses_count: string
  favourites_count: string
  listed_count: string
  description: string
  verified: boolean
  default_profile_image: boolean
}

interface Result {
  prediction: 'bot' | 'human'
  confidence: number
  scores: { bot: number; human: number }
}

const INITIAL: FormData = {
  screen_name: '',
  followers_count: '',
  friends_count: '',
  statuses_count: '',
  favourites_count: '',
  listed_count: '',
  description: '',
  verified: false,
  default_profile_image: false,
}

export default function App() {
  const [form, setForm] = useState<FormData>(INITIAL)
  const [result, setResult] = useState<Result | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  function handleChange(e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) {
    const { name, value, type } = e.target
    setForm(prev => ({
      ...prev,
      [name]: type === 'checkbox' ? (e.target as HTMLInputElement).checked : value,
    }))
  }

  async function handleSubmit(e: React.SyntheticEvent) {
    e.preventDefault()
    setLoading(true)
    setError('')
    setResult(null)

    try {
      const res = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...form,
          followers_count:  Number(form.followers_count),
          friends_count:    Number(form.friends_count),
          statuses_count:   Number(form.statuses_count),
          favourites_count: Number(form.favourites_count),
          listed_count:     Number(form.listed_count),
          verified:         form.verified,
          default_profile_image: form.default_profile_image ? 1 : 0,
        }),
      })
      if (!res.ok) {
        const err = await res.json()
        throw new Error(err.details?.join(', ') || 'Request failed')
      }
      setResult(await res.json())
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Something went wrong')
    } finally {
      setLoading(false)
    }
  }

  const isBot = result?.prediction === 'bot'

  return (
    <div className="min-h-screen bg-[#0f1117] text-slate-200 px-4 py-10">
      <div className="max-w-3xl mx-auto">

        {/* Header */}
        <div className="text-center mb-10">
          <h1 className="text-4xl font-bold tracking-tight text-white mb-2">
            Authen<span className="text-violet-400">Scan</span>
          </h1>
          <p className="text-slate-400 text-sm">
            ML-powered bot & fake account detector · XGBoost · Cresci-2017 · 98.4% accuracy
          </p>
        </div>

        <div className="grid md:grid-cols-2 gap-6">

          {/* Form */}
          <form
            onSubmit={handleSubmit}
            className="bg-[#1a1d27] border border-slate-700 rounded-2xl p-6 space-y-4"
          >
            <h2 className="text-lg font-semibold text-white mb-1">Profile Details</h2>

            <Field label="Username / Screen Name" required>
              <input
                name="screen_name"
                value={form.screen_name}
                onChange={handleChange}
                placeholder="e.g. followback2024"
                required
                className={inputCls}
              />
            </Field>

            <div className="grid grid-cols-2 gap-3">
              <Field label="Followers" required>
                <input name="followers_count" type="number" min="0" value={form.followers_count}
                  onChange={handleChange} placeholder="e.g. 1200" required className={inputCls} />
              </Field>
              <Field label="Following" required>
                <input name="friends_count" type="number" min="0" value={form.friends_count}
                  onChange={handleChange} placeholder="e.g. 3500" required className={inputCls} />
              </Field>
              <Field label="Total Tweets" required>
                <input name="statuses_count" type="number" min="0" value={form.statuses_count}
                  onChange={handleChange} placeholder="e.g. 300" required className={inputCls} />
              </Field>
              <Field label="Likes Given" required>
                <input name="favourites_count" type="number" min="0" value={form.favourites_count}
                  onChange={handleChange} placeholder="e.g. 10" required className={inputCls} />
              </Field>
            </div>

            <Field label="Listed Count">
              <input name="listed_count" type="number" min="0" value={form.listed_count}
                onChange={handleChange} placeholder="e.g. 0" className={inputCls} />
            </Field>

            <Field label="Bio / Description">
              <textarea name="description" value={form.description} onChange={handleChange}
                placeholder="Profile bio..." rows={2}
                className={inputCls + ' resize-none'} />
            </Field>

            <div className="flex gap-6">
              <label className="flex items-center gap-2 text-sm text-slate-300 cursor-pointer">
                <input type="checkbox" name="verified" checked={form.verified}
                  onChange={handleChange} className="accent-violet-500 w-4 h-4" />
                Verified
              </label>
              <label className="flex items-center gap-2 text-sm text-slate-300 cursor-pointer">
                <input type="checkbox" name="default_profile_image"
                  checked={form.default_profile_image} onChange={handleChange}
                  className="accent-violet-500 w-4 h-4" />
                No Profile Photo
              </label>
            </div>

            {error && (
              <p className="text-red-400 text-sm bg-red-900/20 border border-red-700 rounded-lg px-3 py-2">
                {error}
              </p>
            )}

            <button
              type="submit"
              disabled={loading}
              className="w-full py-2.5 rounded-xl font-semibold text-sm bg-violet-600 hover:bg-violet-500 disabled:opacity-50 disabled:cursor-not-allowed transition-colors text-white"
            >
              {loading ? 'Analyzing...' : 'Analyze Profile'}
            </button>
          </form>

          {/* Result panel */}
          <div className="flex flex-col gap-4">
            {!result && !loading && (
              <div className="flex-1 bg-[#1a1d27] border border-slate-700 rounded-2xl p-6 flex flex-col items-center justify-center text-slate-500 text-sm gap-3">
                <svg className="w-12 h-12 opacity-30" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5}
                    d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5}
                    d="M2.458 12C3.732 7.943 7.523 5 12 5c4.477 0 8.268 2.943 9.542 7-1.274 4.057-5.065 7-9.542 7-4.477 0-8.268-2.943-9.542-7z" />
                </svg>
                Fill in profile details and click Analyze
              </div>
            )}

            {loading && (
              <div className="flex-1 bg-[#1a1d27] border border-slate-700 rounded-2xl p-6 flex items-center justify-center">
                <div className="w-8 h-8 border-2 border-violet-500 border-t-transparent rounded-full animate-spin" />
              </div>
            )}

            {result && (
              <div className={`bg-[#1a1d27] border rounded-2xl p-6 space-y-5 ${isBot ? 'border-red-600' : 'border-emerald-600'}`}>
                {/* Verdict */}
                <div className="flex items-center gap-3">
                  <span className={`text-4xl ${isBot ? '' : ''}`}>
                    {isBot ? '🤖' : '👤'}
                  </span>
                  <div>
                    <p className="text-xs text-slate-400 uppercase tracking-widest">Verdict</p>
                    <p className={`text-2xl font-bold ${isBot ? 'text-red-400' : 'text-emerald-400'}`}>
                      {isBot ? 'Bot Detected' : 'Likely Human'}
                    </p>
                  </div>
                </div>

                {/* Confidence bar */}
                <div className="space-y-1.5">
                  <div className="flex justify-between text-xs text-slate-400">
                    <span>Confidence</span>
                    <span className="font-mono font-semibold text-white">{result.confidence}%</span>
                  </div>
                  <div className="w-full h-3 bg-slate-700 rounded-full overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all duration-700 ${isBot ? 'bg-red-500' : 'bg-emerald-500'}`}
                      style={{ width: `${result.confidence}%` }}
                    />
                  </div>
                </div>

                {/* Scores */}
                <div className="grid grid-cols-2 gap-3">
                  <ScoreCard label="Human Score" value={result.scores.human} color="emerald" />
                  <ScoreCard label="Bot Score"   value={result.scores.bot}   color="red" />
                </div>

                {/* Signals summary */}
                <div className="bg-slate-800/50 rounded-xl p-4 space-y-2 text-sm">
                  <p className="text-slate-400 text-xs uppercase tracking-wider mb-2">Key signals analyzed</p>
                  <Signal label="Follow ratio"    value={`${form.followers_count} followers / ${form.friends_count} following`} />
                  <Signal label="Total tweets"    value={form.statuses_count} />
                  <Signal label="Likes given"     value={form.favourites_count} />
                  <Signal label="Has bio"         value={form.description ? 'Yes' : 'No'} />
                  <Signal label="Default photo"   value={form.default_profile_image ? 'Yes' : 'No'} />
                </div>

                <button
                  onClick={() => { setResult(null); setForm(INITIAL) }}
                  className="w-full py-2 rounded-xl text-sm text-slate-400 border border-slate-600 hover:border-slate-400 transition-colors"
                >
                  Analyze another profile
                </button>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}

const inputCls = 'w-full bg-slate-800 border border-slate-600 rounded-lg px-3 py-2 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-violet-500 transition-colors'

function Field({ label, required, children }: { label: string; required?: boolean; children: React.ReactNode }) {
  return (
    <div className="space-y-1">
      <label className="text-xs text-slate-400 font-medium">
        {label} {required && <span className="text-violet-400">*</span>}
      </label>
      {children}
    </div>
  )
}

function ScoreCard({ label, value, color }: { label: string; value: number; color: 'emerald' | 'red' }) {
  const cls = color === 'emerald' ? 'text-emerald-400 bg-emerald-900/20 border-emerald-800' : 'text-red-400 bg-red-900/20 border-red-800'
  return (
    <div className={`rounded-xl border p-3 text-center ${cls}`}>
      <p className="text-xs text-slate-400 mb-1">{label}</p>
      <p className="text-xl font-bold font-mono">{value}%</p>
    </div>
  )
}

function Signal({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="flex justify-between">
      <span className="text-slate-400">{label}</span>
      <span className="text-white font-mono text-xs">{value}</span>
    </div>
  )
}
