import { useState, useEffect, useCallback } from 'react'
import {
  ComposedChart, Area, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, BarChart, Bar, ReferenceLine, Cell
} from 'recharts'
import {
  LayoutDashboard,
  TrendingUp,
  Package,
  Brain,
  Activity,
  RefreshCw,
  Bell,
  Search,
  Sparkles,
  Boxes,
  ShieldCheck,
  ArrowUpRight,
  CalendarDays
} from 'lucide-react'

const navigation = [
  { name: 'Overview', icon: LayoutDashboard },
  { name: 'Forecasting', icon: TrendingUp },
  { name: 'Inventory', icon: Package },
  { name: 'Explainability', icon: Brain },
  { name: 'Monitoring', icon: Activity },
  { name: 'Adaptation', icon: RefreshCw },
]

const descriptions = {
  Overview: 'Self-evolving retail forecasting with foundation time-series models.',
  Forecasting: 'Multi-model quantile forecasts (TimesFM 2.5, Chronos-Bolt, LightGBM & Ensemble).',
  Inventory: 'Risk-aware quantile safety stock and cost-aware replenishment.',
  Explainability: 'Full-feature SHAP and foundation-model context/covariate attribution.',
  Monitoring: 'Quantile coverage, rolling error metrics, and external market signals.',
  Adaptation: 'Autonomous ADWIN/PSI drift detection, retraining, shadow gating, and rollback.',
}

const FALLBACK_FAMILIES = [
  'AUTOMOTIVE', 'BABY CARE', 'BEAUTY', 'BEVERAGES',
  'BOOKS', 'BREAD/BAKERY', 'CELEBRATION', 'CLEANING',
  'DAIRY', 'DELI', 'EGGS', 'FROZEN FOODS',
  'GROCERY I', 'GROCERY II', 'HARDWARE',
  'HOME AND KITCHEN I', 'HOME AND KITCHEN II',
  'HOME APPLIANCES', 'HOME CARE', 'LADIESWEAR',
  'LAWN AND GARDEN', 'LINGERIE', 'LIQUOR,WINE,BEER',
  'MAGAZINES', 'MEATS', 'PERSONAL CARE',
  'PET SUPPLIES', 'PLAYERS AND ELECTRONICS',
  'POULTRY', 'PREPARED FOODS', 'PRODUCE',
  'SCHOOL AND OFFICE SUPPLIES', 'SEAFOOD'
]

function useDatasetCatalog() {
  const [catalog, setCatalog] = useState(null)

  useEffect(() => {
    let active = true
    fetch('/api/v1/dataset/catalog')
      .then(res => (res.ok ? res.json() : null))
      .then(data => {
        if (active && data) setCatalog(data)
      })
      .catch(() => {})
    return () => { active = false }
  }, [])

  const getFamiliesForStore = useCallback(
    storeNbr => {
      const list = catalog?.store_families?.[String(storeNbr)]
      return list && list.length ? list : FALLBACK_FAMILIES
    },
    [catalog]
  )

  const stores = catalog?.stores?.length
    ? catalog.stores
    : Array.from({ length: 54 }, (_, i) => i + 1)

  return { catalog, stores, getFamiliesForStore }
}

function OverviewPage() {
  const [systemStatus, setSystemStatus] = useState('Connecting...')
  const [forecastStatus, setForecastStatus] = useState(null)
  const [monitoringSummary, setMonitoringSummary] = useState(null)
  const [inventorySummary, setInventorySummary] = useState(null)
  const [adaptationStatus, setAdaptationStatus] = useState(null)
  const [performanceData, setPerformanceData] = useState([])
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState('')

  useEffect(() => {
    const loadOverview = async () => {
      setLoading(true)
      setLoadError('')

      try {
        const responses = await Promise.all([
          fetch('/api/v1/system/status'),
          fetch('/api/v1/monitoring/summary'),
          fetch('/api/v1/inventory/summary'),
          fetch('/api/v1/monitoring/daily'),
          fetch('/api/v1/forecast/status'),
          fetch('/api/v1/adaptation/status')
        ])

        if (responses.some(r => !r.ok)) {
          throw new Error('One or more dashboard APIs are unavailable')
        }

        const [system, monitoring, inventory, daily, fcStatus, adaptStatus] =
          await Promise.all(responses.map(r => r.json()))

        setSystemStatus(system.status || 'Unknown')
        setMonitoringSummary(monitoring)
        setInventorySummary(inventory)
        setForecastStatus(fcStatus)
        setAdaptationStatus(adaptStatus)

        setPerformanceData((daily || []).map(item => ({
          ...item,
          date: String(item.date).slice(5),
          WAPE: Number(item.WAPE)
        })))
      } catch (error) {
        setLoadError(error.message || 'Unable to load overview')
        setSystemStatus('Unavailable')
      } finally {
        setLoading(false)
      }
    }

    loadOverview()
  }, [])

  const formatNumber = value =>
    Number(value || 0).toLocaleString(undefined, {
      maximumFractionDigits: 2
    })

  const metrics = [
    {
      label: 'Average Historical WAPE',
      value: monitoringSummary
        ? `${Number(monitoringSummary.overall_metrics.mean_wape).toFixed(2)}%`
        : '—',
      note: 'Historical validation period',
      icon: TrendingUp
    },
    {
      label: 'Valid Inventory Profiles',
      value: inventorySummary
        ? formatNumber(inventorySummary.total_profiles)
        : '—',
      note: 'Zero-404 Store × Family catalog',
      icon: Boxes
    },
    {
      label: 'Active Model / Mode',
      value: forecastStatus ? forecastStatus.model : '—',
      note: adaptationStatus
        ? `Adaptation: ${adaptationStatus.status}`
        : 'Registry-driven serving',
      icon: Activity
    },
    {
      label: 'System Status',
      value: systemStatus,
      note: 'Live API & DB connection',
      icon: ShieldCheck
    }
  ]

  return (
    <>
      {loadError && (
        <div className="mb-6 p-4 bg-red-500/10 border border-red-500/20 rounded-xl text-sm text-red-300">
          Overview data could not be fully loaded: {loadError}
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5">
        {metrics.map(metric => {
          const Icon = metric.icon
          return (
            <div key={metric.label} className="bg-[#111c31] border border-slate-800 rounded-2xl p-5">
              <div className="flex justify-between items-start">
                <p className="text-sm text-slate-400">{metric.label}</p>
                <div className="p-2 rounded-xl bg-blue-500/10 text-blue-400">
                  <Icon size={18} />
                </div>
              </div>
              <h4 className="text-xl font-bold text-white mt-4 break-all">
                {loading ? 'Loading...' : metric.value}
              </h4>
              <p className="text-xs text-slate-500 mt-2">{metric.note}</p>
            </div>
          )
        })}
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6 mt-8">
        <div className="xl:col-span-2 bg-[#111c31] border border-slate-800 rounded-2xl p-6">
          <div className="flex justify-between items-center">
            <div>
              <h4 className="font-semibold text-white">Forecast Performance</h4>
              <p className="text-sm text-slate-500 mt-1">
                Daily WAPE from monitoring pipeline
              </p>
            </div>
            <TrendingUp size={20} className="text-blue-400" />
          </div>

          <div className="mt-6 h-64">
            {loading ? (
              <div className="h-full flex items-center justify-center text-slate-500">
                Loading monitoring data...
              </div>
            ) : performanceData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={performanceData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#263449" />
                  <XAxis dataKey="date" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                  <YAxis
                    stroke="#94a3b8"
                    tick={{ fontSize: 11 }}
                    tickFormatter={value => `${value}%`}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#111c31',
                      border: '1px solid #334155',
                      borderRadius: '10px',
                      color: '#fff'
                    }}
                    formatter={value => [`${Number(value).toFixed(2)}%`, 'WAPE']}
                  />
                  <Line
                    type="monotone"
                    dataKey="WAPE"
                    name="WAPE"
                    stroke="#3b82f6"
                    strokeWidth={2}
                    dot={{ r: 3 }}
                    activeDot={{ r: 5 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-slate-500">
                No monitoring history available.
              </div>
            )}
          </div>
        </div>

        <div className="bg-[#111c31] border border-slate-800 rounded-2xl p-6">
          <div className="flex justify-between items-center">
            <div>
              <h4 className="font-semibold text-white">System Activity</h4>
              <p className="text-sm text-slate-500 mt-1">F12 Architecture Modules</p>
            </div>
            <Activity size={20} className="text-blue-400" />
          </div>
          <div className="space-y-4 mt-6">
            {[
              ['TimesFM 2.5 + Chronos-Bolt', 'Integrated'],
              ['LightGBM Quantiles (Q10/50/90)', 'Operational'],
              ['Autonomous Adaptation Loop', adaptationStatus?.status || 'Autonomous'],
              ['Risk-Aware Inventory Engine', 'Operational'],
              ['Multi-Model XAI (SHAP + Context)', 'Operational'],
              ['External Signals (Weather/Trends)', 'Lagged t-1']
            ].map(([name, status]) => (
              <div key={name} className="flex justify-between items-center gap-3">
                <span className="text-sm text-slate-300">{name}</span>
                <span className="text-xs text-emerald-300 bg-emerald-500/10 border border-emerald-500/20 px-2 py-1 rounded-lg">
                  {status}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="mt-8 bg-blue-500/5 border border-blue-500/20 rounded-2xl p-5 flex gap-4">
        <div className="p-3 bg-blue-500/10 rounded-xl h-fit">
          <Sparkles size={20} className="text-blue-400" />
        </div>
        <div>
          <h4 className="font-semibold text-blue-300">F12 Self-Evolving Intelligence Layer</h4>
          <p className="text-sm text-slate-400 mt-2 leading-relaxed">
            Combines TimesFM 2.5 (200M), Chronos-Bolt, and LightGBM Quantile models with covariate
            residual adapters, conformal Q10/Q50/Q90 calibration, and an autonomous ADWIN + PSI
            drift-triggered retraining, shadow evaluation, and auto-rollback pipeline.
          </p>
          {monitoringSummary && (
            <p className="text-xs text-slate-500 mt-3">
              Monitoring period: {monitoringSummary.monitoring_period.start}
              {' '}to {monitoringSummary.monitoring_period.end}
              {' '}({monitoringSummary.monitoring_period.days} days)
            </p>
          )}
        </div>
      </div>
    </>
  )
}

function ForecastingPage({ stores, getFamiliesForStore }) {
  const [store, setStore] = useState('1')
  const [family, setFamily] = useState('AUTOMOTIVE')
  const [forecastDate, setForecastDate] = useState('2017-08-16')
  const [horizon, setHorizon] = useState('7')
  const [selectedModel, setSelectedModel] = useState('lightgbm')
  const [onpromotion, setOnpromotion] = useState(false)
  const [prediction, setPrediction] = useState(null)
  const [predictionLoading, setPredictionLoading] = useState(false)
  const [predictionError, setPredictionError] = useState('')

  const [historyData, setHistoryData] = useState([])
  const [chartForecasts, setChartForecasts] = useState([])
  const [chartLoading, setChartLoading] = useState(false)
  const [chartError, setChartError] = useState('')

  const validFamilies = getFamiliesForStore(store)

  useEffect(() => {
    if (!validFamilies.includes(family) && validFamilies.length > 0) {
      setFamily(validFamilies[0])
    }
  }, [store, validFamilies, family])

  const runPrediction = async () => {
    setPredictionLoading(true)
    setPredictionError('')
    setPrediction(null)

    try {
      const params = new URLSearchParams({
        store_nbr: store,
        family,
        forecast_date: forecastDate,
        onpromotion: onpromotion ? '1' : '0',
        horizon,
        model: selectedModel
      })

      const response = await fetch(`/api/v1/forecast/predict?${params.toString()}`)
      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail || 'Prediction request failed')
      }

      setPrediction(data)
    } catch (error) {
      setPredictionError(error.message || 'Unable to fetch prediction')
    } finally {
      setPredictionLoading(false)
    }
  }

  useEffect(() => {
    let cancelled = false
    setPrediction(null)
    setPredictionError('')

    const loadChartData = async () => {
      setChartLoading(true)
      setChartError('')
      setHistoryData([])
      setChartForecasts([])

      try {
        const historyParams = new URLSearchParams({
          store_nbr: store,
          family,
          end_date: forecastDate,
          days: '30'
        })

        const predictionParams = new URLSearchParams({
          store_nbr: store,
          family,
          forecast_date: forecastDate,
          onpromotion: onpromotion ? '1' : '0',
          horizon,
          model: selectedModel
        })

        const [historyResponse, predictionResponse] = await Promise.all([
          fetch(`/api/v1/forecast/history?${historyParams.toString()}`),
          fetch(`/api/v1/forecast/predict?${predictionParams.toString()}`)
        ])

        const [history, forecast] = await Promise.all([
          historyResponse.json(),
          predictionResponse.json()
        ])

        if (!historyResponse.ok) {
          throw new Error(history.detail || 'Historical demand request failed')
        }
        if (!predictionResponse.ok) {
          throw new Error(forecast.detail || 'Forecast request failed')
        }
        if (cancelled) return

        setHistoryData(
          (history.records || []).map(item => ({
            date: item.date.slice(5),
            fullDate: item.date,
            actual: Number(item.actual_sales),
            forecast: null,
            qRange: null,
            onpromotion: Number(item.onpromotion || 0),
            is_imputed: item.is_imputed
          }))
        )

        setChartForecasts(
          (forecast.forecasts || []).map(pt => ({
            date: pt.date.slice(5),
            fullDate: pt.date,
            q50: Number(pt.q50),
            q10: Number(pt.q10),
            q90: Number(pt.q90),
            onpromotion: Number(onpromotion ? 1 : 0)
          }))
        )
      } catch (error) {
        if (!cancelled) {
          setChartError(error.message || 'Unable to load forecast chart')
        }
      } finally {
        if (!cancelled) setChartLoading(false)
      }
    }

    if (forecastDate && /^\d{4}-\d{2}-\d{2}$/.test(forecastDate)) {
      loadChartData()
    }

    return () => { cancelled = true }
  }, [store, family, forecastDate, onpromotion, horizon, selectedModel])

  const previousDayActual = historyData.length
    ? Number(historyData[historyData.length - 1].actual)
    : null
  const dayOneForecast = chartForecasts.length ? chartForecasts[0] : null
  const forecastChange = dayOneForecast && previousDayActual !== null
    ? dayOneForecast.q50 - previousDayActual
    : null
  const forecastChangePercent = forecastChange !== null && previousDayActual !== 0
    ? (forecastChange / previousDayActual) * 100
    : null

  const chartData = [
    ...historyData.map((point, index) => ({
      ...point,
      connector: index === historyData.length - 1 ? Number(point.actual) : null,
      isForecast: false
    })),
    ...chartForecasts.map((pt, index) => ({
      date: pt.date,
      fullDate: pt.fullDate,
      actual: null,
      forecast: pt.q50,
      q10: pt.q10,
      q90: pt.q90,
      qRange: [pt.q10, pt.q90],
      connector: index === 0 ? pt.q50 : null,
      onpromotion: pt.onpromotion,
      isForecast: true
    }))
  ]

  return (
    <div className="space-y-6">
      <div className="bg-[#111c31] border border-slate-800 rounded-2xl p-6">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-5">
          <div>
            <h4 className="text-white font-semibold text-lg">Forecast Configuration</h4>
            <p className="text-sm text-slate-500 mt-1">
              Catalog-validated series with foundation &amp; quantile models
            </p>
          </div>

          <div className="flex flex-wrap gap-4">
            <div>
              <label className="block text-xs text-slate-400 mb-2">Store</label>
              <select
                value={store}
                onChange={e => setStore(e.target.value)}
                className="bg-slate-900 border border-slate-700 rounded-xl px-4 py-2.5 text-white min-w-32"
              >
                {stores.map(s => (
                  <option key={s} value={String(s)}>Store {s}</option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs text-slate-400 mb-2">Product Family ({validFamilies.length} valid)</label>
              <select
                value={family}
                onChange={e => setFamily(e.target.value)}
                className="bg-slate-900 border border-slate-700 rounded-xl px-4 py-2.5 text-white min-w-52"
              >
                {validFamilies.map(f => (
                  <option key={f} value={f}>{f}</option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs text-slate-400 mb-2">Model Engine</label>
              <select
                value={selectedModel}
                onChange={e => setSelectedModel(e.target.value)}
                className="bg-slate-900 border border-slate-700 rounded-xl px-4 py-2.5 text-white"
              >
                <option value="ensemble">Ensemble (TimesFM + Chronos + LGBM)</option>
                <option value="timesfm">TimesFM 2.5 (200M) + Adapter</option>
                <option value="chronos">Chronos-Bolt + Adapter</option>
                <option value="lightgbm">LightGBM Quantile V3</option>
              </select>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mt-6">
          <div>
            <label className="block text-xs text-slate-400 mb-2">Forecast Start Date</label>
            <div className="flex gap-2">
              <input
                type="text"
                inputMode="numeric"
                placeholder="YYYY-MM-DD"
                value={forecastDate}
                onChange={e => {
                  const value = e.target.value
                  if (/^\d{0,4}(-\d{0,2})?(-\d{0,2})?$/.test(value)) {
                    setForecastDate(value)
                  }
                }}
                onBlur={e => {
                  const value = e.target.value
                  if (!/^\d{4}-\d{2}-\d{2}$/.test(value) ||
                      Number.isNaN(Date.parse(value)) ||
                      value < '2017-02-01') {
                    setForecastDate('2017-08-16')
                  }
                }}
                className="bg-slate-900 border border-slate-700 rounded-xl px-4 py-2.5 text-white w-full"
              />
              <button
                type="button"
                onClick={() => {
                  const picker = document.getElementById('forecast-calendar-picker')
                  if (picker?.showPicker) picker.showPicker()
                  else picker?.focus()
                }}
                className="bg-slate-800 border border-slate-700 rounded-xl px-3 text-white"
                title="Open calendar"
              >
                <CalendarDays size={18} />
              </button>
              <input
                id="forecast-calendar-picker"
                type="date"
                min="2017-02-01"
                value={/^\d{4}-\d{2}-\d{2}$/.test(forecastDate) ? forecastDate : '2017-08-16'}
                onChange={e => setForecastDate(e.target.value)}
                className="absolute opacity-0 w-px h-px pointer-events-none"
                tabIndex={-1}
              />
            </div>
          </div>

          <div>
            <label className="block text-xs text-slate-400 mb-2">Horizon (Days)</label>
            <select
              value={horizon}
              onChange={e => setHorizon(e.target.value)}
              className="bg-slate-900 border border-slate-700 rounded-xl px-4 py-2.5 text-white w-full"
            >
              <option value="1">1 Day</option>
              <option value="7">7 Days</option>
              <option value="14">14 Days</option>
              <option value="16">16 Days</option>
            </select>
          </div>

          <div>
            <label className="block text-xs text-slate-400 mb-2">Promotion</label>
            <label className="flex items-center gap-3 bg-slate-900 border border-slate-700 rounded-xl px-4 py-2.5 text-white cursor-pointer">
              <input
                type="checkbox"
                checked={onpromotion}
                onChange={e => setOnpromotion(e.target.checked)}
                className="accent-blue-500"
              />
              <span>{onpromotion ? 'Promotion Active' : 'No Promotion'}</span>
            </label>
          </div>

          <div className="flex items-end">
            <button
              onClick={runPrediction}
              disabled={predictionLoading || !forecastDate}
              className="w-full bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white font-semibold rounded-xl px-5 py-2.5 transition-colors"
            >
              {predictionLoading ? 'Forecasting...' : 'Run Quantile Forecast'}
            </button>
          </div>
        </div>

        {predictionError && (
          <div className="mt-4 p-4 bg-red-500/10 border border-red-500/20 rounded-xl text-sm text-red-300">
            {predictionError}
          </div>
        )}

        {prediction && (
          <div className="mt-5 p-5 bg-emerald-500/10 border border-emerald-500/20 rounded-2xl">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
              <div>
                <p className="text-sm text-emerald-300">Day-1 Median Forecast (Q50) · {prediction.model_used}</p>
                <h4 className="text-3xl font-bold text-white mt-2">
                  {Number(prediction.q50).toFixed(2)} units
                </h4>
                <p className="text-xs text-slate-300 mt-2">
                  80% Interval [Q10 – Q90]: <span className="font-semibold text-white">{Number(prediction.q10).toFixed(2)} – {Number(prediction.q90).toFixed(2)}</span> units · {prediction.horizon}-day horizon
                </p>
              </div>
              <div className="bg-slate-900/80 rounded-xl p-4">
                <p className="text-xs text-slate-400">Store · Family · Start</p>
                <p className="text-white font-semibold mt-1">
                  Store {prediction.store_nbr} · {prediction.family} · {prediction.forecast_date}
                </p>
              </div>
            </div>
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-5">
        {[
          { label: 'Active Model Route', value: selectedModel.toUpperCase(), note: `${horizon}-day multi-step quantile output` },
          { label: 'Day-1 Q50 Median', value: dayOneForecast ? `${dayOneForecast.q50.toFixed(2)}` : '—', note: 'Point / median forecast' },
          {
            label: 'Day-1 Q10 – Q90 Band',
            value: dayOneForecast ? `${dayOneForecast.q10.toFixed(1)} – ${dayOneForecast.q90.toFixed(1)}` : '—',
            note: 'Conformal 80% prediction interval'
          },
          {
            label: 'Forecast vs Previous Day',
            value: forecastChangePercent === null
              ? '—'
              : `${forecastChangePercent > 0 ? '+' : ''}${forecastChangePercent.toFixed(1)}%`,
            note: previousDayActual === null || !dayOneForecast
              ? 'Awaiting forecast data'
              : `${previousDayActual.toFixed(2)} → ${dayOneForecast.q50.toFixed(2)} units`
          }
        ].map(metric => (
          <div key={metric.label} className="bg-[#111c31] border border-slate-800 rounded-2xl p-5">
            <p className="text-sm text-slate-400">{metric.label}</p>
            <h4 className="text-xl font-bold text-white mt-3">{metric.value}</h4>
            <p className="text-xs text-slate-500 mt-2">{metric.note}</p>
          </div>
        ))}
      </div>

      <div className="bg-[#111c31] border border-slate-800 rounded-2xl p-6">
        <div className="flex flex-col sm:flex-row justify-between gap-3 mb-6">
          <div>
            <h4 className="text-lg font-semibold text-white">Historical Demand &amp; Probabilistic Forecast (Q10–Q90)</h4>
            <p className="text-sm text-slate-500 mt-1">
              30-day actual sales followed by {horizon}-day Q50 median and shaded Q10–Q90 uncertainty interval
            </p>
          </div>
          <div className="flex gap-4 text-xs items-center">
            <span className="flex items-center gap-2 text-slate-400">
              <span className="w-3 h-3 rounded-sm bg-blue-500" /> Actual
            </span>
            <span className="flex items-center gap-2 text-slate-400">
              <span className="w-3 h-3 rounded-sm bg-violet-500" /> Q50 Forecast
            </span>
            <span className="flex items-center gap-2 text-slate-400">
              <span className="w-3 h-3 rounded-sm bg-violet-400/40" /> Q10–Q90 Band
            </span>
          </div>
        </div>

        {chartError && (
          <div className="mb-4 p-3 bg-red-500/10 border border-red-500/20 rounded-xl text-sm text-red-300">
            {chartError}
          </div>
        )}

        <div className="w-full h-80">
          {chartLoading ? (
            <div className="h-full flex items-center justify-center text-slate-500">
              Running quantile forecast...
            </div>
          ) : chartData.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={chartData}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis
                  dataKey="date"
                  stroke="#64748b"
                  interval="preserveStartEnd"
                  angle={-40}
                  textAnchor="end"
                  height={65}
                  tick={{ fontSize: 10 }}
                />
                <YAxis stroke="#64748b" tick={{ fontSize: 11 }} width={50} domain={[0, 'auto']} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    border: '1px solid #334155',
                    borderRadius: '12px',
                    color: '#fff'
                  }}
                  labelFormatter={(label, payload) => {
                    const point = payload?.[0]?.payload
                    if (!point) return label
                    return `${point.isForecast ? 'Forecast' : 'Historical'}: ${point.fullDate || label}`
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="qRange"
                  name="Q10–Q90 Interval"
                  stroke="none"
                  fill="#a78bfa"
                  fillOpacity={0.25}
                />
                <Line
                  type="linear"
                  dataKey="actual"
                  name="Actual Demand"
                  stroke="#3b82f6"
                  strokeWidth={2.5}
                  dot={{ r: 2.5, fill: '#3b82f6' }}
                  connectNulls={false}
                />
                <Line
                  type="linear"
                  dataKey="connector"
                  stroke="#a78bfa"
                  strokeWidth={2}
                  strokeDasharray="5 5"
                  dot={false}
                  legendType="none"
                  connectNulls={false}
                />
                {dayOneForecast && (
                  <ReferenceLine
                    x={dayOneForecast.date}
                    stroke="#a78bfa"
                    strokeDasharray="4 4"
                    label={{ value: 'FORECAST', position: 'insideTopRight', fill: '#c4b5fd', fontSize: 10 }}
                  />
                )}
                <Line
                  type="monotone"
                  dataKey="forecast"
                  name="Q50 Median"
                  stroke="#a78bfa"
                  strokeWidth={3}
                  dot={{ r: 4, fill: '#a78bfa', stroke: '#fff', strokeWidth: 1.5 }}
                  connectNulls={false}
                />
              </ComposedChart>
            </ResponsiveContainer>
          ) : (
            <div className="h-full flex items-center justify-center text-slate-500">
              No chart data available.
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

function InventoryPage({ stores, getFamiliesForStore }) {
  const [statusFilter, setStatusFilter] = useState('All')
  const [inventoryStore, setInventoryStore] = useState('1')
  const [inventoryFamily, setInventoryFamily] = useState('AUTOMOTIVE')
  const [customStock, setCustomStock] = useState('')
  const [leadTimeDays, setLeadTimeDays] = useState('7')
  const [holdingCost, setHoldingCost] = useState('0.5')
  const [stockoutCost, setStockoutCost] = useState('4.0')
  const [inventoryRecommendation, setInventoryRecommendation] = useState(null)
  const [inventoryLoading, setInventoryLoading] = useState(false)
  const [inventoryError, setInventoryError] = useState('')

  const [inventorySummary, setInventorySummary] = useState(null)
  const [inventoryData, setInventoryData] = useState([])
  const [dataLoading, setDataLoading] = useState(true)
  const [dataError, setDataError] = useState('')
  const [currentPage, setCurrentPage] = useState(1)

  const pageSize = 25
  const validFamilies = getFamiliesForStore(inventoryStore)

  useEffect(() => {
    if (!validFamilies.includes(inventoryFamily) && validFamilies.length > 0) {
      setInventoryFamily(validFamilies[0])
    }
  }, [inventoryStore, validFamilies, inventoryFamily])

  useEffect(() => {
    const loadInventoryData = async () => {
      setDataLoading(true)
      setDataError('')

      try {
        const [summaryResponse, profilesResponse] = await Promise.all([
          fetch('/api/v1/inventory/summary'),
          fetch('/api/v1/inventory/profiles')
        ])

        const summaryData = await summaryResponse.json()
        const profilesData = await profilesResponse.json()

        if (!summaryResponse.ok) throw new Error(summaryData.detail || 'Unable to load inventory summary')
        if (!profilesResponse.ok) throw new Error(profilesData.detail || 'Unable to load inventory profiles')

        setInventorySummary(summaryData)
        setInventoryData(profilesData.records || [])
      } catch (error) {
        setDataError(error.message || 'Unable to load inventory data')
      } finally {
        setDataLoading(false)
      }
    }

    loadInventoryData()
  }, [])

  const fetchInventoryRecommendation = async () => {
    setInventoryLoading(true)
    setInventoryError('')
    setInventoryRecommendation(null)

    try {
      const body = {
        store_nbr: Number(inventoryStore),
        family: inventoryFamily,
        stock_on_hand: customStock !== '' ? Number(customStock) : null,
        lead_time_days: Number(leadTimeDays) || 7,
        review_period_days: 7,
        holding_cost_per_unit: Number(holdingCost) || 0.5,
        stockout_cost_per_unit: Number(stockoutCost) || 4.0,
        forecast_model: 'lightgbm'
      }

      const response = await fetch('/api/v1/inventory/recommendation', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      })

      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Inventory request failed')

      setInventoryRecommendation(data)
    } catch (error) {
      setInventoryError(error.message || 'Unable to fetch recommendation')
    } finally {
      setInventoryLoading(false)
    }
  }

  const filteredData = inventoryData.filter(item =>
    statusFilter === 'All' || item.inventory_status === statusFilter
  )

  const totalPages = Math.max(1, Math.ceil(filteredData.length / pageSize))
  const safePage = Math.min(currentPage, totalPages)
  const paginatedData = filteredData.slice((safePage - 1) * pageSize, safePage * pageSize)

  const formatNumber = value =>
    Number(value || 0).toLocaleString(undefined, { maximumFractionDigits: 2 })

  const statusStyle = {
    Healthy: 'bg-emerald-500/10 text-emerald-400 border-emerald-500/20',
    Reorder: 'bg-amber-500/10 text-amber-400 border-amber-500/20',
    Critical: 'bg-red-500/10 text-red-400 border-red-500/20'
  }

  const metrics = [
    {
      label: 'All Valid Profiles',
      value: inventorySummary ? formatNumber(inventorySummary.total_profiles) : '—',
      note: inventorySummary ? `${inventorySummary.active_90d_profiles} active + ${inventorySummary.fallback_profiles} fallback` : 'Store × Family'
    },
    {
      label: 'Reorder Profiles',
      value: inventorySummary ? formatNumber(inventorySummary.reorder_profiles) : '—',
      note: 'At or below reorder point'
    },
    {
      label: 'Critical Profiles',
      value: inventorySummary ? formatNumber(inventorySummary.critical_profiles) : '—',
      note: 'At or below safety stock'
    },
    {
      label: 'Recommended Units',
      value: inventorySummary ? formatNumber(inventorySummary.total_recommended_units) : '—',
      note: 'Simulated baseline replenishment'
    }
  ]

  return (
    <div className="space-y-6">
      {dataError && (
        <div className="p-4 bg-red-500/10 border border-red-500/20 rounded-xl text-sm text-red-300">
          Inventory data could not be loaded: {dataError}
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5">
        {metrics.map(metric => (
          <div key={metric.label} className="bg-[#111c31] border border-slate-800 rounded-2xl p-5">
            <p className="text-sm text-slate-400">{metric.label}</p>
            <h4 className="text-2xl font-bold text-white mt-4">
              {dataLoading ? 'Loading...' : metric.value}
            </h4>
            <p className="text-xs text-slate-500 mt-2">{metric.note}</p>
          </div>
        ))}
      </div>

      <div className="bg-[#111c31] border border-slate-800 rounded-2xl p-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h4 className="text-lg font-semibold text-white">Quantile &amp; Cost-Aware Inventory Replenishment</h4>
            <p className="text-sm text-slate-500 mt-1">
              Uses Q50/Q90 demand forecasts and configurable stock/cost overrides across all 1,729 valid series
            </p>
          </div>

          <div>
            <label className="block text-xs text-slate-400 mb-2">Filter by status</label>
            <select
              value={statusFilter}
              onChange={e => { setStatusFilter(e.target.value); setCurrentPage(1) }}
              className="bg-slate-900 border border-slate-700 rounded-xl px-4 py-2.5 text-white"
            >
              {['All', 'Healthy', 'Reorder', 'Critical'].map(status => (
                <option key={status} value={status}>{status}</option>
              ))}
            </select>
          </div>
        </div>

        <div className="mt-6 p-5 bg-slate-900/70 border border-blue-500/20 rounded-2xl">
          <div className="grid grid-cols-1 md:grid-cols-3 lg:grid-cols-6 gap-4">
            <div>
              <label className="block text-xs text-slate-400 mb-2">Store</label>
              <select
                value={inventoryStore}
                onChange={e => setInventoryStore(e.target.value)}
                className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2.5 text-white w-full"
              >
                {stores.map(s => (
                  <option key={s} value={String(s)}>Store {s}</option>
                ))}
              </select>
            </div>

            <div className="lg:col-span-2">
              <label className="block text-xs text-slate-400 mb-2">Product Family</label>
              <select
                value={inventoryFamily}
                onChange={e => setInventoryFamily(e.target.value)}
                className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2.5 text-white w-full"
              >
                {validFamilies.map(f => (
                  <option key={f} value={f}>{f}</option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs text-slate-400 mb-2">Stock Override (opt.)</label>
              <input
                type="number"
                min="0"
                placeholder="Auto 40% ROP"
                value={customStock}
                onChange={e => setCustomStock(e.target.value)}
                className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2.5 text-white w-full"
              />
            </div>

            <div>
              <label className="block text-xs text-slate-400 mb-2">Lead Time (days)</label>
              <input
                type="number"
                min="1"
                max="60"
                value={leadTimeDays}
                onChange={e => setLeadTimeDays(e.target.value)}
                className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2.5 text-white w-full"
              />
            </div>

            <div className="flex items-end">
              <button
                onClick={fetchInventoryRecommendation}
                disabled={inventoryLoading}
                className="w-full bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white font-semibold rounded-xl px-4 py-2.5 transition-colors"
              >
                {inventoryLoading ? 'Calculating...' : 'Calculate'}
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mt-4">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Holding Cost ($/unit)</label>
              <input
                type="number"
                step="0.1"
                min="0"
                value={holdingCost}
                onChange={e => setHoldingCost(e.target.value)}
                className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-white w-full"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Stockout Cost ($/unit)</label>
              <input
                type="number"
                step="0.5"
                min="0"
                value={stockoutCost}
                onChange={e => setStockoutCost(e.target.value)}
                className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-white w-full"
              />
            </div>
          </div>

          {inventoryError && (
            <div className="mt-4 p-4 bg-red-500/10 border border-red-500/20 rounded-xl text-sm text-red-300">
              {inventoryError}
            </div>
          )}

          {inventoryRecommendation && (
            <div className="mt-5 border border-emerald-500/20 bg-emerald-500/5 rounded-2xl p-5">
              <div className="flex flex-col md:flex-row md:justify-between md:items-center gap-4">
                <div>
                  <p className="text-emerald-300 text-sm">
                    {inventoryRecommendation.sizing_method} · {inventoryRecommendation.activity_status}
                  </p>
                  <h5 className="text-xl text-white font-bold mt-1">
                    Store {inventoryRecommendation.store_nbr} · {inventoryRecommendation.family}
                  </h5>
                </div>
                <div className="flex gap-3 flex-wrap">
                  <span className={`px-3 py-2 rounded-lg text-sm border ${statusStyle[inventoryRecommendation.inventory_status] || ''}`}>
                    {inventoryRecommendation.inventory_status}
                  </span>
                  <span className="px-3 py-2 rounded-lg bg-slate-800 text-slate-200 text-sm">
                    Priority: {inventoryRecommendation.priority}
                  </span>
                </div>
              </div>

              <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 mt-5">
                {[
                  ['Q50 / Avg Daily Demand', inventoryRecommendation.q50_daily_forecast ?? inventoryRecommendation.avg_daily_demand],
                  ['Q90 Daily Tail', inventoryRecommendation.q90_daily_forecast ?? '—'],
                  ['Safety Stock', inventoryRecommendation.safety_stock],
                  ['Reorder Point', inventoryRecommendation.reorder_point],
                  ['Order-up-to Level', inventoryRecommendation.order_up_to_level],
                  [`Stock (${inventoryRecommendation.stock_source})`, inventoryRecommendation.simulated_stock_on_hand],
                  ['Recommended Order', inventoryRecommendation.recommended_order_qty],
                  ['Est. Holding / Risk Cost', `$${formatNumber(inventoryRecommendation.estimated_holding_cost)} / $${formatNumber(inventoryRecommendation.estimated_stockout_risk_cost)}`]
                ].map(([label, value]) => (
                  <div key={label} className="bg-slate-900 border border-slate-800 rounded-xl p-4">
                    <p className="text-xs text-slate-400">{label}</p>
                    <p className="text-lg font-bold text-white mt-2">
                      {typeof value === 'number' ? formatNumber(value) : value}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        <div className="overflow-x-auto mt-6">
          <table className="w-full text-sm text-left min-w-[1050px]">
            <thead className="text-xs uppercase tracking-wider text-slate-500 border-b border-slate-800">
              <tr>
                <th className="pb-4 pr-4">Store</th>
                <th className="pb-4 pr-4">Product Family</th>
                <th className="pb-4 pr-4">Activity</th>
                <th className="pb-4 pr-4">Avg. Daily Demand</th>
                <th className="pb-4 pr-4">Stock (Sim)</th>
                <th className="pb-4 pr-4">Safety Stock</th>
                <th className="pb-4 pr-4">Reorder Point</th>
                <th className="pb-4 pr-4">Suggested Order</th>
                <th className="pb-4">Status</th>
              </tr>
            </thead>
            <tbody>
              {paginatedData.map(item => (
                <tr key={`${item.store_nbr}-${item.family}`} className="border-b border-slate-800/70 hover:bg-slate-800/30">
                  <td className="py-3.5 pr-4 text-slate-300">Store {item.store_nbr}</td>
                  <td className="py-3.5 pr-4 text-white font-medium">{item.family}</td>
                  <td className="py-3.5 pr-4 text-xs text-slate-400">{item.activity_status}</td>
                  <td className="py-3.5 pr-4 text-slate-300">{formatNumber(item.avg_daily_demand)}</td>
                  <td className="py-3.5 pr-4 text-slate-300">{formatNumber(item.simulated_stock_on_hand)}</td>
                  <td className="py-3.5 pr-4 text-slate-300">{formatNumber(item.safety_stock)}</td>
                  <td className="py-3.5 pr-4 text-slate-300">{formatNumber(item.reorder_point)}</td>
                  <td className="py-3.5 pr-4 text-blue-400 font-medium">{formatNumber(item.recommended_order_qty)}</td>
                  <td className="py-3.5">
                    <span className={`px-3 py-1 rounded-lg text-xs border ${statusStyle[item.inventory_status] || ''}`}>
                      {item.inventory_status}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="flex items-center justify-between gap-3 mt-5">
          <p className="text-xs text-slate-500">Page {safePage} of {totalPages} ({formatNumber(filteredData.length)} profiles)</p>
          <div className="flex gap-2">
            <button onClick={() => setCurrentPage(p => Math.max(1, p - 1))} disabled={safePage <= 1} className="px-4 py-2 rounded-lg border border-slate-700 text-slate-300 disabled:opacity-40">Previous</button>
            <button onClick={() => setCurrentPage(p => Math.min(totalPages, p + 1))} disabled={safePage >= totalPages} className="px-4 py-2 rounded-lg border border-slate-700 text-slate-300 disabled:opacity-40">Next</button>
          </div>
        </div>
      </div>
    </div>
  )
}

function ExplainabilityPage({ stores, getFamiliesForStore }) {
  const [store, setStore] = useState('49')
  const [family, setFamily] = useState('DAIRY')
  const [forecastDate, setForecastDate] = useState('2017-08-16')
  const [xaiModel, setXaiModel] = useState('lightgbm')
  const [globalData, setGlobalData] = useState([])
  const [regimeShift, setRegimeShift] = useState([])
  const [localData, setLocalData] = useState([])
  const [methodLabel, setMethodLabel] = useState('SHAP TreeExplainer')
  const [prediction, setPrediction] = useState(null)
  const [baseline, setBaseline] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [loaded, setLoaded] = useState(false)
  const [globalSampleSize, setGlobalSampleSize] = useState(null)

  const validFamilies = getFamiliesForStore(store)

  useEffect(() => {
    if (!validFamilies.includes(family) && validFamilies.length > 0) {
      setFamily(validFamilies[0])
    }
  }, [store, validFamilies, family])

  const loadExplanations = async () => {
    setLoading(true)
    setError('')
    setLoaded(false)
    try {
      const globalResponse = await fetch('/api/v1/explainability/global')
      if (!globalResponse.ok) throw new Error('Global SHAP request failed: ' + globalResponse.status)
      const globalResult = await globalResponse.json()

      const localUrl = `/api/v1/explainability/predict?store_nbr=${encodeURIComponent(store)}&family=${encodeURIComponent(family)}&forecast_date=${encodeURIComponent(forecastDate)}&model=${encodeURIComponent(xaiModel)}`
      const localResponse = await fetch(localUrl)
      if (!localResponse.ok) {
        const detail = await localResponse.text()
        throw new Error('Local attribution failed: ' + localResponse.status + ' ' + detail)
      }
      const localResult = await localResponse.json()

      setGlobalData((globalResult.importance || []).map(item => ({
        feature: item.feature.replaceAll('_', ' ').replace(/\b\w/g, c => c.toUpperCase()),
        value: item.mean_abs_shap
      })))
      setRegimeShift(globalResult.regime_shift || [])
      setGlobalSampleSize(globalResult.sample_size)
      setMethodLabel(localResult.method || 'SHAP TreeExplainer')

      setLocalData((localResult.top_features || []).map(item => ({
        feature: item.feature.replaceAll('_', ' ').replace(/\b\w/g, c => c.toUpperCase()),
        value: item.shap_value
      })))

      setPrediction(localResult.prediction)
      setBaseline(localResult.base_value)
      setLoaded(true)
    } catch (err) {
      setError(err.message || 'Unable to load explanations.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        {[
          { label: 'Attribution Engine', value: methodLabel, note: 'Supports LightGBM SHAP & Foundation Context Occlusion' },
          { label: 'Local Drivers Shown', value: loaded ? String(localData.length) : '—', note: 'Top contributing features/windows' },
          { label: 'Global Sample (Recent Window)', value: globalSampleSize !== null ? globalSampleSize.toLocaleString() : '—', note: 'Post-drift global importance sample' },
        ].map(metric => (
          <div key={metric.label} className="bg-[#111c31] border border-slate-800 rounded-2xl p-5">
            <p className="text-sm text-slate-400">{metric.label}</p>
            <h4 className="text-lg font-bold text-white mt-4">{metric.value}</h4>
            <p className="text-xs text-slate-500 mt-2">{metric.note}</p>
          </div>
        ))}
      </div>

      <div className="bg-[#111c31] border border-slate-800 rounded-2xl p-6">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-5">
          <div>
            <h4 className="text-lg font-semibold text-white">Local Multi-Model Prediction Attribution</h4>
            <p className="text-sm text-slate-500 mt-1">Inspect LightGBM full-feature SHAP or TimesFM/Chronos context + covariate drivers</p>
          </div>

          <div className="flex flex-wrap gap-3">
            <select value={store} onChange={e => setStore(e.target.value)} className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2.5 text-white">
              {stores.map(s => <option key={s} value={String(s)}>Store {s}</option>)}
            </select>
            <select value={family} onChange={e => setFamily(e.target.value)} className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2.5 text-white">
              {validFamilies.map(f => <option key={f} value={f}>{f}</option>)}
            </select>
            <select value={xaiModel} onChange={e => setXaiModel(e.target.value)} className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2.5 text-white">
              <option value="lightgbm">LightGBM SHAP</option>
              <option value="timesfm">TimesFM 2.5 Attribution</option>
              <option value="chronos">Chronos-Bolt Attribution</option>
            </select>
            <input type="date" value={forecastDate} onChange={e => setForecastDate(e.target.value)} className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2.5 text-white" />
            <button onClick={loadExplanations} disabled={loading} className="bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white font-medium rounded-xl px-5 py-2.5">
              {loading ? 'Explaining...' : 'Load Explanation'}
            </button>
          </div>
        </div>

        {error && (
          <div className="mt-5 bg-red-500/10 border border-red-500/30 rounded-xl p-4 text-sm text-red-300">{error}</div>
        )}

        {loaded && (
          <>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-5 mt-6">
              <div className="bg-slate-900/70 rounded-xl border border-slate-800 p-5">
                <p className="text-sm text-slate-400">Predicted Demand (Clamped &ge; 0)</p>
                <h3 className="text-3xl font-bold text-white mt-3">{Number(prediction).toFixed(2)}</h3>
                <p className="text-xs text-slate-500 mt-2">{`Store ${store} · ${family} · ${forecastDate}`}</p>
              </div>
              <div className="bg-slate-900/70 rounded-xl border border-slate-800 p-5">
                <p className="text-sm text-slate-400">Baseline Reference Value</p>
                <h3 className="text-3xl font-bold text-white mt-3">{Number(baseline).toFixed(2)}</h3>
                <p className="text-xs text-slate-500 mt-2">{methodLabel}</p>
              </div>
            </div>

            <div className="mt-6" style={{ width: '100%', height: Math.max(320, localData.length * 40) }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={localData} layout="vertical" margin={{ top: 8, right: 24, left: 20, bottom: 8 }}>
                  <CartesianGrid stroke="#334155" strokeDasharray="3 3" horizontal={false} />
                  <XAxis type="number" stroke="#94a3b8" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <YAxis type="category" dataKey="feature" width={170} stroke="#94a3b8" tick={{ fill: '#cbd5e1', fontSize: 11 }} />
                  <ReferenceLine x={0} stroke="#e2e8f0" strokeWidth={1.5} />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '8px', color: '#f8fafc' }} />
                  <Bar dataKey="value" radius={[4, 4, 4, 4]}>
                    {localData.map((item, index) => (
                      <Cell key={`shap-${item.feature}-${index}`} fill={Number(item.value) >= 0 ? '#10b981' : '#ef4444'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </>
        )}
      </div>

      {globalData.length > 0 && (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
          <div className="bg-[#111c31] border border-slate-800 rounded-2xl p-6">
            <h4 className="text-lg font-semibold text-white">Global Feature Importance</h4>
            <div className="w-full h-[360px] mt-4">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={globalData} layout="vertical" margin={{ left: 30, right: 20 }}>
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                  <XAxis type="number" stroke="#64748b" tick={{ fontSize: 11 }} />
                  <YAxis dataKey="feature" type="category" stroke="#64748b" tick={{ fontSize: 11 }} width={150} />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '12px', color: '#fff' }} />
                  <Bar dataKey="value" fill="#3b82f6" radius={[0, 5, 5, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="bg-[#111c31] border border-slate-800 rounded-2xl p-6">
            <h4 className="text-lg font-semibold text-white">Pre- vs. Post-Drift Importance Shift</h4>
            <div className="overflow-x-auto mt-4">
              <table className="w-full text-sm text-left">
                <thead className="text-xs text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="py-2 pr-3">Feature</th>
                    <th className="py-2 pr-3">Baseline</th>
                    <th className="py-2 pr-3">Recent</th>
                    <th className="py-2">Delta</th>
                  </tr>
                </thead>
                <tbody>
                  {regimeShift.slice(0, 10).map(r => (
                    <tr key={r.feature} className="border-b border-slate-800/60">
                      <td className="py-2 pr-3 text-slate-200">{r.feature}</td>
                      <td className="py-2 pr-3 text-slate-400">{Number(r.baseline_importance).toFixed(3)}</td>
                      <td className="py-2 pr-3 text-white">{Number(r.recent_importance).toFixed(3)}</td>
                      <td className={`py-2 font-medium ${r.delta >= 0 ? 'text-emerald-400' : 'text-amber-400'}`}>
                        {r.delta >= 0 ? '+' : ''}{Number(r.delta).toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

function MonitoringPage() {
  const [summary, setSummary] = useState(null)
  const [dailyData, setDailyData] = useState([])
  const [signalsData, setSignalsData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const loadMonitoring = async () => {
    setLoading(true)
    setError('')
    try {
      const [summaryResponse, dailyResponse, signalsResponse] = await Promise.all([
        fetch('/api/v1/monitoring/summary'),
        fetch('/api/v1/monitoring/daily'),
        fetch('/api/v1/dataset/signals?days=30')
      ])
      if (!summaryResponse.ok) throw new Error('Summary API failed')
      if (!dailyResponse.ok) throw new Error('Daily API failed')

      const summaryResult = await summaryResponse.json()
      const dailyResult = await dailyResponse.json()
      const signalsResult = signalsResponse.ok ? await signalsResponse.json() : null

      setSummary(summaryResult)
      setSignalsData(signalsResult)
      setDailyData(dailyResult.map(item => ({
        ...item,
        date: item.date.slice(5),
        mae: item.MAE,
        wape: item.WAPE
      })))
    } catch (err) {
      setError(err.message || 'Unable to load monitoring data.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { loadMonitoring() }, [])

  const metrics = summary ? [
    { label: 'Average MAE', value: summary.overall_metrics.mean_mae.toFixed(2), note: `${summary.monitoring_period.days}-day window` },
    { label: 'Average WAPE', value: summary.overall_metrics.mean_wape.toFixed(2) + '%', note: 'Weighted absolute error' },
    { label: 'Mean Pinball Loss', value: (summary.overall_metrics.mean_pinball_loss ?? 0).toFixed(2), note: 'Quantile calibration metric' },
    { label: '80% Interval Coverage', value: ((summary.overall_metrics.mean_coverage_80 ?? 0.8) * 100).toFixed(1) + '%', note: 'Target: 80.0%' },
  ] : []

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row justify-between items-start gap-4">
        <div>
          <h3 className="text-lg font-semibold text-white">Model Performance &amp; External Market Signals</h3>
          <p className="text-sm text-slate-400 mt-1">Streaming error metrics, quantile coverage, and t-1 lagged Ecuador signals</p>
        </div>
        <button onClick={loadMonitoring} disabled={loading} className="bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white font-medium rounded-xl px-5 py-2.5">
          {loading ? 'Refreshing...' : 'Refresh Monitoring'}
        </button>
      </div>

      {error && <div className="bg-red-500/10 border border-red-500/30 rounded-xl p-4 text-sm text-red-300">{error}</div>}

      {summary && (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5">
            {metrics.map(metric => (
              <div key={metric.label} className="bg-[#111c31] border border-slate-800 rounded-2xl p-5">
                <p className="text-sm text-slate-400">{metric.label}</p>
                <h4 className="text-2xl font-bold text-white mt-4">{metric.value}</h4>
                <p className="text-xs text-slate-500 mt-2">{metric.note}</p>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
            <div className="bg-[#111c31] border border-slate-800 rounded-2xl p-6">
              <h4 className="text-lg font-semibold text-white">Daily MAE Trend</h4>
              <div className="w-full h-72 mt-4">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={dailyData}>
                    <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                    <XAxis dataKey="date" stroke="#64748b" tick={{ fontSize: 11 }} />
                    <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                    <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '12px', color: '#fff' }} />
                    <Line type="monotone" dataKey="mae" stroke="#3b82f6" strokeWidth={2.5} dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="bg-[#111c31] border border-slate-800 rounded-2xl p-6">
              <h4 className="text-lg font-semibold text-white">Daily WAPE (%)</h4>
              <div className="w-full h-72 mt-4">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={dailyData}>
                    <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                    <XAxis dataKey="date" stroke="#64748b" tick={{ fontSize: 11 }} />
                    <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                    <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '12px', color: '#fff' }} />
                    <Bar dataKey="wape" fill="#8b5cf6" radius={[5, 5, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </>
      )}

      {signalsData?.metadata?.providers && (
        <div className="bg-[#111c31] border border-slate-800 rounded-2xl p-6">
          <h4 className="text-lg font-semibold text-white">External Signals Pipeline ({signalsData.metadata.leakage_policy})</h4>
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4 mt-4">
            {Object.entries(signalsData.metadata.providers).map(([key, info]) => (
              <div key={key} className="bg-slate-900/70 border border-slate-800 rounded-xl p-4">
                <p className="text-xs uppercase text-slate-400">{info.provider}</p>
                <p className="text-base font-semibold text-white mt-1">{info.status}</p>
                <p className="text-xs text-slate-400 mt-1">{info.rows?.toLocaleString()} rows · {info.source_type}</p>
                <p className="text-xs text-slate-500 mt-2">{info.detail}</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

function AdaptationPage() {
  const [statusData, setStatusData] = useState(null)
  const [triggerData, setTriggerData] = useState([])
  const [comparisonData, setComparisonData] = useState([])
  const [replayResult, setReplayResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [actionLoading, setActionLoading] = useState(false)
  const [actionMessage, setActionMessage] = useState('')
  const [error, setError] = useState('')

  const loadAdaptation = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const endpoints = [
        '/api/v1/adaptation/status',
        '/api/v1/adaptation/triggers',
        '/api/v1/adaptation/comparison'
      ]
      const responses = await Promise.all(endpoints.map(ep => fetch(ep)))
      for (const r of responses) {
        if (!r.ok) throw new Error('Adaptation API failed: HTTP ' + r.status)
      }
      const [status, triggers, comparison] = await Promise.all(responses.map(r => r.json()))
      setStatusData(status)
      setTriggerData(triggers)
      setComparisonData(comparison)
    } catch (err) {
      setError(err.message || 'Unable to load adaptation data.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { loadAdaptation() }, [loadAdaptation])

  const triggerAction = async (url, method = 'POST', body = undefined) => {
    setActionLoading(true)
    setActionMessage('')
    setError('')
    try {
      const res = await fetch(url, {
        method,
        headers: { 'Content-Type': 'application/json' },
        body: body ? JSON.stringify(body) : undefined
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || `Action failed: HTTP ${res.status}`)

      if (url.includes('/replay')) {
        setReplayResult(data)
        setActionMessage(`Replay completed (${data.replay_period?.days} days). Drift detected: ${data.drift_report?.drift_detected}.`)
      } else if (url.includes('/run')) {
        setActionMessage(`Cycle completed: ${data.decision} (Active: ${data.active_model || 'unchanged'}).`)
      } else if (url.includes('/rollback')) {
        setActionMessage(`Rolled back active model to ${data.active_model}.`)
      } else {
        setActionMessage('Configuration updated.')
      }
      await loadAdaptation()
    } catch (err) {
      setError(err.message || 'Adaptation action failed.')
    } finally {
      setActionLoading(false)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white">Autonomous Self-Evolving Adaptation</h1>
          <p className="text-sm text-slate-400 mt-1">
            ADWIN + PSI drift triggers, recency-weighted challenger retraining, shadow gate &amp; auto-rollback
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            onClick={() => triggerAction('/api/v1/adaptation/run', 'POST', { force_retrain: true })}
            disabled={actionLoading}
            className="bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white rounded-xl px-4 py-2.5 text-sm font-medium"
          >
            {actionLoading ? 'Working...' : 'Run Adaptation Cycle'}
          </button>
          <button
            onClick={() => triggerAction('/api/v1/adaptation/replay', 'POST', { inject_market_shock: true })}
            disabled={actionLoading}
            className="bg-violet-600 hover:bg-violet-500 disabled:opacity-50 text-white rounded-xl px-4 py-2.5 text-sm font-medium"
          >
            Replay &amp; Simulate Drift
          </button>
          <button
            onClick={() => triggerAction('/api/v1/adaptation/rollback', 'POST')}
            disabled={actionLoading}
            className="bg-amber-600 hover:bg-amber-500 disabled:opacity-50 text-white rounded-xl px-4 py-2.5 text-sm font-medium"
          >
            Rollback
          </button>
          {statusData && (
            <button
              onClick={() => triggerAction('/api/v1/adaptation/config', 'PATCH', { auto_adapt_enabled: !statusData.automatic_retraining })}
              disabled={actionLoading}
              className="bg-slate-700 hover:bg-slate-600 text-white rounded-xl px-4 py-2.5 text-sm font-medium"
            >
              {statusData.automatic_retraining ? 'Pause Auto-Adapt' : 'Enable Auto-Adapt'}
            </button>
          )}
        </div>
      </div>

      {actionMessage && (
        <div className="rounded-2xl border border-emerald-500/30 bg-emerald-500/10 p-4 text-sm text-emerald-300">
          {actionMessage}
        </div>
      )}
      {error && (
        <div className="rounded-2xl border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-300">
          {error}
        </div>
      )}

      {statusData && (
        <>
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
            {[
              { label: 'Adaptation Mode', value: statusData.status, detail: statusData.automatic_retraining ? 'Autonomous closed-loop active' : 'Manual oversight', color: 'text-emerald-400' },
              { label: 'Active Champion Model', value: statusData.active_model || '—', detail: `Rollback: ${statusData.previous_model || 'none'}`, color: 'text-blue-400' },
              { label: 'Trigger Events', value: String(triggerData.length), detail: 'ADWIN / PSI / Rolling WAPE', color: 'text-amber-400' },
              { label: 'Last Cycle Decision', value: statusData.last_decision || 'Ready', detail: statusData.last_cycle_at || 'Awaiting run', color: 'text-slate-200' },
            ].map((item, i) => (
              <div key={i} className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
                <p className="text-sm text-slate-400">{item.label}</p>
                <p className={`text-lg font-bold mt-2 break-all ${item.color}`}>{item.value}</p>
                <p className="text-xs text-slate-500 mt-2">{item.detail}</p>
              </div>
            ))}
          </div>

          {replayResult?.daily_stream && (
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              <h2 className="text-lg font-semibold text-white mb-2">
                Streaming Drift Replay ({replayResult.drift_report?.severity}: {replayResult.drift_report?.reason})
              </h2>
              <div className="h-64 mt-4">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={replayResult.daily_stream}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                    <XAxis dataKey="date" stroke="#94a3b8" tick={{ fontSize: 10 }} />
                    <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                    <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: '10px', color: '#fff' }} />
                    <Line type="monotone" dataKey="wape" name="Daily WAPE (%)" stroke="#f59e0b" strokeWidth={2.5} dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
            <h2 className="text-lg font-semibold text-white mb-4">Champion vs. Challenger Comparison</h2>
            {comparisonData.length > 0 ? (
              <div className="overflow-x-auto">
                <table className="w-full text-sm text-left">
                  <thead className="text-slate-400 border-b border-slate-800">
                    <tr>
                      <th className="py-3 pr-4">Model</th>
                      <th className="py-3 pr-4">MAE</th>
                      <th className="py-3 pr-4">RMSE</th>
                      <th className="py-3 pr-4">WAPE (%)</th>
                      <th className="py-3 pr-4">Protocol</th>
                      <th className="py-3">Decision</th>
                    </tr>
                  </thead>
                  <tbody>
                    {comparisonData.map((item, i) => (
                      <tr key={i} className="border-b border-slate-800/60 last:border-0">
                        <td className="py-3 pr-4 text-white">{item.Model}</td>
                        <td className="py-3 pr-4 text-white">{Number(item.MAE).toFixed(2)}</td>
                        <td className="py-3 pr-4 text-white">{Number(item.RMSE).toFixed(2)}</td>
                        <td className="py-3 pr-4 text-white">{Number(item['WAPE (%)']).toFixed(2)}%</td>
                        <td className="py-3 pr-4 text-slate-400">{item.Evaluation_Protocol}</td>
                        <td className="py-3 text-emerald-400 text-xs">{item.Decision}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="text-sm text-slate-500">Comparison data unavailable.</p>
            )}
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
            <h2 className="text-lg font-semibold text-white mb-4">Adaptation Trigger History</h2>
            {triggerData.length > 0 ? (
              <div className="overflow-x-auto">
                <table className="w-full text-sm text-left">
                  <thead className="text-slate-400 border-b border-slate-800">
                    <tr>
                      <th className="py-3 pr-4">Date</th>
                      <th className="py-3 pr-4">MAE</th>
                      <th className="py-3 pr-4">Rolling / Incumbent MAE</th>
                      <th className="py-3 pr-4">Reason</th>
                      <th className="py-3">Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {triggerData.map((item, i) => (
                      <tr key={i} className="border-b border-slate-800/60 last:border-0">
                        <td className="py-3 pr-4 text-slate-400 whitespace-nowrap">{item.date}</td>
                        <td className="py-3 pr-4 text-white">{Number(item.MAE).toFixed(2)}</td>
                        <td className="py-3 pr-4 text-white">{Number(item.MAE_rolling_3d).toFixed(2)}</td>
                        <td className="py-3 pr-4 text-slate-400">{item.trigger_reason}</td>
                        <td className="py-3">
                          <span className="px-2 py-1 rounded-full text-xs bg-amber-500/10 text-amber-400">{item.status}</span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="text-sm text-slate-500">No recorded adaptation triggers.</p>
            )}
          </div>
        </>
      )}

      {loading && !statusData && <div className="text-slate-400">Loading adaptation state...</div>}
    </div>
  )
}

function App() {
  const [activePage, setActivePage] = useState('Overview')
  const [backendConnected, setBackendConnected] = useState(null)
  const { stores, getFamiliesForStore } = useDatasetCatalog()

  useEffect(() => {
    let active = true
    fetch('/health')
      .then(res => { if (active) setBackendConnected(res.ok) })
      .catch(() => { if (active) setBackendConnected(false) })
    return () => { active = false }
  }, [])

  return (
    <div className="min-h-screen bg-[#0b1120] text-slate-200 flex">
      <aside className="w-64 border-r border-slate-800 bg-[#0f172a] flex flex-col min-h-screen">
        <div className="px-6 py-6 border-b border-slate-800">
          <div className="flex items-center gap-3">
            <div className="h-10 w-10 rounded-xl bg-blue-600 flex items-center justify-center">
              <Sparkles size={22} className="text-white" />
            </div>
            <div>
              <h1 className="text-xl font-bold text-white">F12</h1>
              <p className="text-xs text-slate-400">Retail Intelligence</p>
            </div>
          </div>
        </div>

        <div className="px-4 pt-6">
          <p className="text-xs uppercase tracking-widest text-slate-500 px-3 mb-3">Workspace</p>
          <nav className="space-y-1">
            {navigation.map((item) => {
              const Icon = item.icon
              const isActive = activePage === item.name
              return (
                <button
                  key={item.name}
                  onClick={() => setActivePage(item.name)}
                  className={`w-full flex items-center gap-3 px-3 py-3 rounded-xl text-sm transition-colors ${
                    isActive
                      ? 'bg-blue-600/15 text-blue-400 border border-blue-500/20'
                      : 'text-slate-400 hover:bg-slate-800 hover:text-white'
                  }`}
                >
                  <Icon size={18} />
                  {item.name}
                </button>
              )
            })}
          </nav>
        </div>

        <div className="mt-auto p-4">
          <div className="p-4 rounded-xl border border-slate-800 bg-slate-900/70">
            <p className="text-xs text-slate-500">Architecture Mode</p>
            <p className="text-sm font-medium text-white mt-1">Self-Evolving v2.0</p>
            <div className="flex items-center gap-2 mt-3">
              <span className="w-2 h-2 rounded-full bg-emerald-400" />
              <span className="text-xs text-slate-400">Foundation + ADWIN</span>
            </div>
          </div>
        </div>
      </aside>

      <main className="flex-1 min-w-0">
        <header className="h-20 border-b border-slate-800 flex items-center justify-between px-8">
          <div>
            <h2 className="text-lg font-semibold text-white">{activePage}</h2>
            <p className="text-xs text-slate-500 mt-1">{descriptions[activePage]}</p>
          </div>
          <div className="flex items-center gap-4">
            <div className="hidden md:flex items-center gap-2 bg-slate-900 border border-slate-800 rounded-xl px-3 py-2 text-slate-500">
              <Search size={16} /><span className="text-sm">Search dashboard</span>
            </div>
            <button className="relative p-2 rounded-xl hover:bg-slate-800">
              <Bell size={20} className="text-slate-400" />
              <span className="absolute top-1 right-1 w-2 h-2 rounded-full bg-blue-500" />
            </button>
            <div className="h-9 w-9 rounded-full bg-gradient-to-br from-blue-500 to-indigo-600 flex items-center justify-center text-sm font-bold text-white">F12</div>
          </div>
        </header>

        <div className="p-8">
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 mb-8">
            <div>
              <h3 className="text-2xl font-bold text-white">{activePage === 'Overview' ? 'Retail Intelligence Dashboard' : activePage}</h3>
              <p className="text-slate-400 mt-2">{descriptions[activePage]}</p>
            </div>
            <div className="flex items-center gap-2 text-sm bg-slate-900 border border-slate-800 px-4 py-2 rounded-xl">
              <span className={`w-2 h-2 rounded-full ${backendConnected === true ? 'bg-emerald-400' : backendConnected === false ? 'bg-red-400' : 'bg-amber-400'}`} />
              <span className="text-slate-300">Backend integration</span>
              <span className={backendConnected === true ? 'text-emerald-400' : backendConnected === false ? 'text-red-400' : 'text-amber-400'}>
                {backendConnected === true ? 'Connected' : backendConnected === false ? 'Disconnected' : 'Checking...'}
              </span>
            </div>
          </div>

          {activePage === 'Overview' ? (
            <OverviewPage />
          ) : activePage === 'Forecasting' ? (
            <ForecastingPage stores={stores} getFamiliesForStore={getFamiliesForStore} />
          ) : activePage === 'Inventory' ? (
            <InventoryPage stores={stores} getFamiliesForStore={getFamiliesForStore} />
          ) : activePage === 'Explainability' ? (
            <ExplainabilityPage stores={stores} getFamiliesForStore={getFamiliesForStore} />
          ) : activePage === 'Monitoring' ? (
            <MonitoringPage />
          ) : (
            <AdaptationPage />
          )}

          <footer className="mt-10 border-t border-slate-800 pt-6 flex flex-col sm:flex-row justify-between gap-3 text-xs text-slate-500">
            <span>F12 · Self-Evolving Retail Demand Forecasting</span>
            <span className="flex items-center gap-2"><ArrowUpRight size={14} /> TimesFM 2.5 · Chronos-Bolt · ADWIN/PSI Adaptation</span>
          </footer>
        </div>
      </main>
    </div>
  )
}

export default App
