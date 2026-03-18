// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.


import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import ConnectionStatus from './ConnectionStatus'

interface ViewStatusPageProps {
  onNavigateHome: () => void
}

type PipelineState = 'idle' | 'loading' | 'completed' | 'error'

const ViewStatusPage: React.FC<ViewStatusPageProps> = ({ onNavigateHome }) => {
  const [projects, setProjects] = useState<string[]>([])
  const [selectedProject, setSelectedProject] = useState<string>('')
  const [pipelineStatus, setPipelineStatus] = useState<PipelineState>('idle')
  const [autoRefineLog, setAutoRefineLog] = useState<string>('')
  const [executionLog, setExecutionLog] = useState<string>('')
  const [autoRefineStatus, setAutoRefineStatus] = useState<string>('Unknown')
  const [executionStatusRaw, setExecutionStatusRaw] = useState<string | null>(null)
  const [isFetching, setIsFetching] = useState<boolean>(false)
  const [projectsLoading, setProjectsLoading] = useState<boolean>(false)
  const [executionLogAvailable, setExecutionLogAvailable] = useState<boolean>(false)
  const [insightsMarkdown, setInsightsMarkdown] = useState<string | null>(null)
  const [paramsJson, setParamsJson] = useState<string | null>(null)
  const [pipelineSvgDataUri, setPipelineSvgDataUri] = useState<string | null>(null)
  const [pipelineImageMeta, setPipelineImageMeta] = useState<{ fileName?: string | null; updatedAt?: string | null } | null>(null)
  const [pipelineImageError, setPipelineImageError] = useState<string | null>(null)
  const [isPipelineImageModalOpen, setIsPipelineImageModalOpen] = useState(false)
  const [hasViewedPipelineImage, setHasViewedPipelineImage] = useState(false)
  const [hasApprovedFinetuning, setHasApprovedFinetuning] = useState(false)
  const [pipelineImageScale, setPipelineImageScale] = useState(1)
  const [pipelineImagePan, setPipelineImagePan] = useState<{ x: number; y: number }>({ x: 0, y: 0 })
  const [isInsightsModalOpen, setIsInsightsModalOpen] = useState(false)
  const [isParamsModalOpen, setIsParamsModalOpen] = useState(false)
  const [hasViewedInsights, setHasViewedInsights] = useState(false)
  const [hasViewedParams, setHasViewedParams] = useState(false)
  const pollingRef = useRef<number | null>(null)
  const modalPanningRef = useRef(false)
  const modalPanStartRef = useRef<{ x: number; y: number; originX: number; originY: number } | null>(null)
  const dropdownRef = useRef<HTMLDivElement | null>(null)
  const [isDropdownOpen, setIsDropdownOpen] = useState<boolean>(false)
  const [dropdownFocusedIndex, setDropdownFocusedIndex] = useState<number>(-1)

  const insightsAvailable = useMemo(() => {
    return Boolean(insightsMarkdown && insightsMarkdown.trim().length > 0)
  }, [insightsMarkdown])

  const paramsAvailable = useMemo(() => {
    return Boolean(paramsJson && paramsJson.trim().length > 0)
  }, [paramsJson])

  const clearPolling = useCallback(() => {
    if (pollingRef.current !== null) {
      window.clearInterval(pollingRef.current)
      pollingRef.current = null
    }
  }, [])

  const resetPipelineView = useCallback(() => {
    setPipelineStatus('idle')
    setAutoRefineLog('')
    setExecutionLog('')
    setAutoRefineStatus('Unknown')
    setExecutionStatusRaw(null)
    setExecutionLogAvailable(false)
    setInsightsMarkdown(null)
    setParamsJson(null)
    setPipelineSvgDataUri(null)
    setPipelineImageMeta(null)
    setPipelineImageError(null)
    setIsPipelineImageModalOpen(false)
    setHasViewedPipelineImage(false)
    setPipelineImageScale(1)
    setPipelineImagePan({ x: 0, y: 0 })
  setHasApprovedFinetuning(false)
    setIsInsightsModalOpen(false)
    setIsParamsModalOpen(false)
    setHasViewedInsights(false)
    setHasViewedParams(false)
    clearPolling()
  }, [clearPolling])

  useEffect(() => {
    const fetchProjects = async () => {
      setProjectsLoading(true)
      try {
        const response = await fetch('/api/get_projects')
        if (!response.ok) {
          console.error(`Failed to load projects (${response.status})`)
          setProjects([])
          return
        }

        const data = await response.json()
        if (Array.isArray(data?.projects)) {
          setProjects(data.projects)
        } else {
          setProjects([])
        }
      } catch (error) {
        console.error('Error loading projects:', error)
        setProjects([])
      } finally {
        setProjectsLoading(false)
      }
    }

    fetchProjects()
  }, [])

  const formatLogContent = useCallback((log?: string | null) => {
    if (!log) return ''
    return log.replace(/\u0000/g, '').trim()
  }, [])

  const derivePipelineStatus = useCallback((autoRefine: string, execution?: string | null): PipelineState => {
    const autoRefineNormalized = (autoRefine || '').trim().toLowerCase()
    const executionNormalized = (execution || '').trim().toLowerCase()

    if (executionNormalized === 'success') {
      return 'completed'
    }

    if (["error", "failed", "failure"].includes(executionNormalized)) {
      return 'error'
    }

    if (executionNormalized.includes('running') || executionNormalized.includes('progress')) {
      return 'loading'
    }

    if (autoRefineNormalized === 'success') {
      return 'loading'
    }

    if (autoRefineNormalized.includes('running') || autoRefineNormalized.includes('progress') || autoRefineNormalized === 'in process') {
      return 'loading'
    }

    if (["error", "failed", "failure"].includes(autoRefineNormalized)) {
      return 'error'
    }

    if (autoRefineNormalized === 'pending' || autoRefineNormalized === 'unknown') {
      return 'loading'
    }

    return 'idle'
  }, [])

  const fetchPipelineData = useCallback(async (
    projectName: string,
    options: { includeExecution?: boolean; includeExecutionLog?: boolean } = {}
  ) => {
    if (!projectName) return
    setIsFetching(true)

    try {
      const shouldIncludeExecution = options.includeExecution ?? hasApprovedFinetuning
      const shouldIncludeExecutionLog = options.includeExecutionLog ?? shouldIncludeExecution
      const params = new URLSearchParams()
      params.append('include_artifacts', 'true')
      params.append('include_execution', shouldIncludeExecution ? 'true' : 'false')
      if (shouldIncludeExecutionLog) {
        params.append('include_execution_log', 'true')
      }

      const query = params.toString()
      const response = await fetch(`/api/get_pipeline/${encodeURIComponent(projectName)}${query ? `?${query}` : ''}`)
      if (!response.ok) {
        console.error(`Failed to load pipeline data (${response.status})`)
        // Don't set error on transient HTTP failures; keep current state
        return
      }

      const data = await response.json()

      const rawAutoRefineStatus: string = data?.hpo?.status?.trim() || ''
      const normalizedAutoRefineStatus = rawAutoRefineStatus || 'Unknown'
      setAutoRefineStatus(normalizedAutoRefineStatus)
      setAutoRefineLog(formatLogContent(data?.hpo?.log))

      let executionStatusForPipeline: string | null = null

      if (shouldIncludeExecution && data?.execution) {
        const rawExecutionStatusInput = typeof data.execution.status === 'string' ? data.execution.status.trim() : ''
        if (rawExecutionStatusInput) {
          executionStatusForPipeline = rawExecutionStatusInput
          setExecutionStatusRaw(rawExecutionStatusInput)
        } else {
          executionStatusForPipeline = null
          setExecutionStatusRaw(null)
        }
        setExecutionLogAvailable(Boolean(data.execution?.log_available))
        if (shouldIncludeExecutionLog) {
          setExecutionLog(formatLogContent(data.execution?.log))
        }
      } else {
        executionStatusForPipeline = null
        setExecutionStatusRaw(null)
        setExecutionLogAvailable(false)
        if (!shouldIncludeExecutionLog) {
          setExecutionLog('')
        }
      }

      if (data?.artifacts) {
        const insightsPayload = typeof data.artifacts.insights_markdown === 'string' && data.artifacts.insights_markdown.trim().length > 0
          ? data.artifacts.insights_markdown
          : null
        setInsightsMarkdown(insightsPayload)
        const paramsPayloadRaw = typeof data.artifacts.params_json === 'string' && data.artifacts.params_json.trim().length > 0
          ? data.artifacts.params_json
          : null
        if (paramsPayloadRaw) {
          try {
            const parsed = JSON.parse(paramsPayloadRaw)
            setParamsJson(JSON.stringify(parsed, null, 2))
          } catch {
            setParamsJson(paramsPayloadRaw)
          }
        } else {
          setParamsJson(null)
        }
        const svgPayload = typeof data.artifacts.selected_pipeline_svg === 'string' && data.artifacts.selected_pipeline_svg.trim().length > 0
          ? data.artifacts.selected_pipeline_svg
          : null
        setPipelineSvgDataUri(svgPayload)
        setPipelineImageMeta({
          fileName: data.artifacts.selected_pipeline_svg_name ?? null,
          updatedAt: data.artifacts.selected_pipeline_svg_updated_at ?? null
        })
        setPipelineImageError(!svgPayload && normalizedAutoRefineStatus.toLowerCase() === 'success'
          ? 'Pipeline visualization not found yet. Refresh after AutoRefine completes.'
          : null)
      } else {
        setInsightsMarkdown(null)
        setParamsJson(null)
        setPipelineSvgDataUri(null)
        setPipelineImageMeta(null)
        setPipelineImageError(null)
      }

      setPipelineStatus(derivePipelineStatus(normalizedAutoRefineStatus, executionStatusForPipeline))
    } catch (error) {
      console.error('Error fetching pipeline data:', error)
      // Don't set error status on transient fetch failures; keep current state
    } finally {
      setIsFetching(false)
    }
  }, [derivePipelineStatus, formatLogContent, hasApprovedFinetuning])

  useEffect(() => {
    if (!selectedProject) {
      resetPipelineView()
      return
    }

    resetPipelineView()
    fetchPipelineData(selectedProject, { includeExecution: hasApprovedFinetuning, includeExecutionLog: hasApprovedFinetuning })

    return () => {
      clearPolling()
    }
  }, [selectedProject, fetchPipelineData, resetPipelineView, clearPolling, hasApprovedFinetuning])

  useEffect(() => {
    if (!selectedProject) return

    if (pipelineStatus === 'completed' || pipelineStatus === 'error') {
      clearPolling()
      return
    }

    const autoRefineStatusNormalized = autoRefineStatus.trim().toLowerCase()
    const intervalMs = autoRefineStatusNormalized === 'success' ? 10000 : 5000
    clearPolling()
    pollingRef.current = window.setInterval(() => {
      fetchPipelineData(selectedProject, { includeExecution: hasApprovedFinetuning })
    }, intervalMs)

    return () => {
      clearPolling()
    }
  }, [selectedProject, fetchPipelineData, pipelineStatus, autoRefineStatus, clearPolling, hasApprovedFinetuning])

  const statusBadgeClass = useCallback((status: string) => {
    const normalized = status.trim().toLowerCase()
    if (normalized === 'success') return 'bg-green-100 text-green-700 border border-green-200'
    if (
      ['error', 'failed', 'failure'].includes(normalized) ||
      normalized.includes('autorefine failed')
    ) {
      return 'bg-red-100 text-red-700 border border-red-200'
    }
    if (normalized.includes('waiting')) return 'bg-amber-100 text-amber-700 border border-amber-200'
    if (normalized === 'pending' || normalized === 'unknown') return 'bg-gray-100 text-gray-600 border border-gray-200'
    if (normalized.includes('running') || normalized.includes('progress') || normalized.includes('processing')) return 'bg-blue-100 text-blue-700 border border-blue-200'
    return 'bg-gray-100 text-gray-600 border border-gray-200'
  }, [])

  const pipelineStatusLabel = useMemo(() => {
    switch (pipelineStatus) {
      case 'loading':
        return 'Processing'
      case 'completed':
        return 'Completed'
      case 'error':
        return 'Error'
      case 'idle':
      default:
        return 'Idle'
    }
  }, [pipelineStatus])

  const autoRefineStatusNormalized = useMemo(() => autoRefineStatus.trim().toLowerCase(), [autoRefineStatus])

  const executionStatusDisplay = useMemo(() => {
    const normalizedAutoRefine = autoRefineStatusNormalized
    const executionRaw = executionStatusRaw?.trim() ?? ''
    const normalizedExecution = executionRaw.toLowerCase()

    if (['error', 'failed', 'failure'].includes(normalizedAutoRefine)) {
      return 'AutoRefine failed'
    }

    if (normalizedAutoRefine.includes('running') || normalizedAutoRefine.includes('progress')) {
      return 'Waiting for AutoRefine completion'
    }

    if (normalizedAutoRefine === 'success') {
      if (!hasApprovedFinetuning) {
        return 'Waiting for approval'
      }
      if (!executionRaw) {
        return 'Processing'
      }
      return executionRaw
    }

    if (!normalizedAutoRefine || normalizedAutoRefine === 'pending' || normalizedAutoRefine === 'unknown') {
      return 'Pending'
    }

    if (normalizedExecution) {
      return executionStatusRaw ?? 'Processing'
    }

    return autoRefineStatus
  }, [autoRefineStatusNormalized, autoRefineStatus, executionStatusRaw, hasApprovedFinetuning])

  const isExecutionSuccess = useMemo(() => executionStatusDisplay.trim().toLowerCase() === 'success', [executionStatusDisplay])

  const hasAutoRefineSucceeded = autoRefineStatusNormalized === 'success'

  const clampModalScale = useCallback((value: number) => {
    return Math.min(4, Math.max(0.5, value))
  }, [])

  const handleModalZoomChange = useCallback((delta: number) => {
    setPipelineImageScale(prev => clampModalScale(prev + delta))
  }, [clampModalScale])

  const handleModalZoomIn = useCallback(() => {
    handleModalZoomChange(0.25)
  }, [handleModalZoomChange])

  const handleModalZoomOut = useCallback(() => {
    handleModalZoomChange(-0.25)
  }, [handleModalZoomChange])

  const handleModalResetView = useCallback(() => {
    setPipelineImageScale(1)
    setPipelineImagePan({ x: 0, y: 0 })
  }, [])

  const handleOpenPipelineImageModal = useCallback(() => {
    if (!pipelineSvgDataUri) return
    setPipelineImageScale(1)
    setPipelineImagePan({ x: 0, y: 0 })
    setIsPipelineImageModalOpen(true)
    setHasViewedPipelineImage(true)
  }, [pipelineSvgDataUri])

  const handleClosePipelineImageModal = useCallback(() => {
    setIsPipelineImageModalOpen(false)
    modalPanningRef.current = false
    modalPanStartRef.current = null
  }, [])

  const handleModalPointerDown = useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    if (!pipelineSvgDataUri) return
    const element = event.currentTarget
    event.preventDefault()
    element.setPointerCapture(event.pointerId)
    modalPanningRef.current = true
    modalPanStartRef.current = {
      x: event.clientX,
      y: event.clientY,
      originX: pipelineImagePan.x,
      originY: pipelineImagePan.y
    }
  }, [pipelineSvgDataUri, pipelineImagePan])

  const handleModalPointerMove = useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    if (!modalPanningRef.current || !modalPanStartRef.current) return
    const { x, y, originX, originY } = modalPanStartRef.current
    const deltaX = event.clientX - x
    const deltaY = event.clientY - y
    setPipelineImagePan({ x: originX + deltaX, y: originY + deltaY })
  }, [])

  const handleModalPointerUp = useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId)
    }
    modalPanningRef.current = false
    modalPanStartRef.current = null
  }, [])

  const handleApproveFinetuning = useCallback(() => {
    if (hasApprovedFinetuning) return
    if (!hasViewedInsights || !hasViewedParams) {
      window.alert('Please review the AutoRefine insights and parameters before continuing.')
      return
    }
    setHasApprovedFinetuning(true)
    setExecutionLog('')
    if (selectedProject) {
      fetchPipelineData(selectedProject, { includeExecution: true, includeExecutionLog: true })
    }
  }, [hasApprovedFinetuning, hasViewedInsights, hasViewedParams, selectedProject, fetchPipelineData])

  const handleOpenInsightsModal = useCallback(() => {
    if (!insightsAvailable) return
    setIsInsightsModalOpen(true)
    setHasViewedInsights(true)
  }, [insightsAvailable])

  const handleCloseInsightsModal = useCallback(() => {
    setIsInsightsModalOpen(false)
  }, [])

  const handleOpenParamsModal = useCallback(() => {
    if (!paramsAvailable) return
    setIsParamsModalOpen(true)
    setHasViewedParams(true)
  }, [paramsAvailable])

  const handleCloseParamsModal = useCallback(() => {
    setIsParamsModalOpen(false)
  }, [])

  useEffect(() => {
    setPipelineImageScale(1)
    setPipelineImagePan({ x: 0, y: 0 })
    if (!pipelineSvgDataUri) {
      setIsPipelineImageModalOpen(false)
      setHasViewedPipelineImage(false)
    }
  }, [pipelineSvgDataUri])

  useEffect(() => {
    if (!selectedProject) return
    if (!hasApprovedFinetuning) return
    if (!isExecutionSuccess) return
    if (!executionLogAvailable) return
    if (executionLog.length > 0) return

    fetchPipelineData(selectedProject, { includeExecution: true, includeExecutionLog: true })
  }, [selectedProject, hasApprovedFinetuning, isExecutionSuccess, executionLogAvailable, executionLog.length, fetchPipelineData])

  const handleProjectSelect = useCallback((project: string) => {
    setSelectedProject(project)
    setIsDropdownOpen(false)
    setDropdownFocusedIndex(-1)
  }, [])

  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (!dropdownRef.current) return
      if (!dropdownRef.current.contains(event.target as Node)) {
        setIsDropdownOpen(false)
        setDropdownFocusedIndex(-1)
      }
    }

    window.addEventListener('mousedown', handleClickOutside)
    return () => {
      window.removeEventListener('mousedown', handleClickOutside)
    }
  }, [])

  useEffect(() => {
    if (!insightsAvailable) {
      setIsInsightsModalOpen(false)
      setHasViewedInsights(false)
    }
  }, [insightsAvailable])

  useEffect(() => {
    if (!paramsAvailable) {
      setIsParamsModalOpen(false)
      setHasViewedParams(false)
    }
  }, [paramsAvailable])

  return (
    <div className="flex flex-col h-screen overflow-hidden bg-gradient-to-br from-blue-50 via-indigo-50 to-purple-50 dark:from-gray-900 dark:via-gray-800 dark:to-gray-900">
      <header className="sticky top-0 z-20 border-b border-gray-200/80 dark:border-gray-700/50 bg-white/80 dark:bg-gray-900/80 backdrop-blur-lg shadow-sm">
        <div className="mx-auto max-w-7xl px-4">
          <div className="flex h-12 items-center justify-between">
            <div className="flex items-center gap-2">
              <svg className="h-5 w-5 text-primary drop-shadow-sm" fill="none" viewBox="0 0 48 48">
                <path d="M13.8261 30.5736C16.7203 29.8826 20.2244 29.4783 24 29.4783C27.7756 29.4783 31.2797 29.8826 34.1739 30.5736C36.9144 31.2278 39.9967 32.7669 41.3563 33.8352L24.8486 7.36089C24.4571 6.73303 23.5429 6.73303 23.1514 7.36089L6.64374 33.8352C8.00331 32.7669 11.0856 31.2278 13.8261 30.5736Z" fill="currentColor"/>
              </svg>
              <div>
                <h1 className="text-sm font-bold text-gray-900 dark:text-white">AutoAdapt</h1>
                <p className="text-[9px] text-gray-500 dark:text-gray-400">Domain Adaptation Platform</p>
              </div>
            </div>
            <ConnectionStatus />
          </div>
        </div>
      </header>

      <main className="flex-1 overflow-y-auto">
        <div className="mx-auto max-w-7xl px-8 py-6">
          <div className="flex items-center text-xs mb-3">
            <button
              type="button"
              onClick={onNavigateHome}
              className="font-medium text-primary dark:text-blue-300 hover:text-primary transition-colors"
            >
              Home
            </button>
            <span className="mx-2 text-gray-400 dark:text-gray-500">/</span>
            <span className="font-medium text-gray-500 dark:text-gray-400">View Stats</span>
          </div>

          <div className="text-center mb-5">
            <h1 className="text-2xl font-bold text-gray-900 dark:text-white">
              View Pipeline Status {selectedProject && (
                <span className="text-primary">{`for ${selectedProject}`}</span>
              )}
            </h1>
            <p className="text-xs text-gray-600 dark:text-gray-400 mt-1">
              Choose a project to monitor its pipeline execution progress
            </p>
          </div>

          <div className="mb-6 flex flex-col text-left max-w-sm" ref={dropdownRef}>
            <label className="text-xs font-medium text-gray-600 dark:text-gray-300 mb-1 uppercase tracking-wider">
              Select Project
            </label>
            <div className="relative">
              <button
                type="button"
                onClick={() => {
                  if (projectsLoading || projects.length === 0) return
                  setIsDropdownOpen(prev => !prev)
                  if (!isDropdownOpen) {
                    const activeIndex = projects.findIndex(project => project === selectedProject)
                    setDropdownFocusedIndex(activeIndex)
                  }
                }}
                className="w-full px-3 py-2 rounded-md border border-gray-300 dark:border-gray-600 bg-white dark:bg-gray-800 text-sm text-gray-800 dark:text-gray-100 focus:outline-none focus:ring-2 focus:ring-primary/60 flex items-center justify-between shadow-sm"
                disabled={projectsLoading || projects.length === 0}
                aria-haspopup="listbox"
                aria-expanded={isDropdownOpen}
              >
                <span className="truncate">
                  {projectsLoading ? 'Loading projects...' : selectedProject || 'Select a project'}
                </span>
                <span className="ml-2 text-gray-400 dark:text-gray-500 text-xs">▼</span>
              </button>

              {isDropdownOpen && (
                <div className="mt-2 max-h-48 overflow-y-auto rounded-lg border border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-800 shadow-xl divide-y divide-gray-100 dark:divide-gray-700">
                  {projects.length === 0 ? (
                    <div className="px-3 py-2 text-sm text-gray-500 dark:text-gray-400">No projects found</div>
                  ) : (
                    projects.map((project, index) => {
                      const isActive = project === selectedProject
                      const isFocused = index === dropdownFocusedIndex
                      return (
                        <button
                          type="button"
                          key={project}
                          onClick={() => handleProjectSelect(project)}
                          className={`w-full px-3 py-2 text-left text-sm transition-colors ${isActive ? 'bg-indigo-50 text-indigo-700 dark:bg-indigo-900/40 dark:text-indigo-200' : 'text-gray-700 dark:text-gray-200'} ${isFocused && !isActive ? 'bg-gray-100 dark:bg-gray-800/70' : ''}`}
                        >
                          {project}
                        </button>
                      )
                    })
                  )}
                </div>
              )}
            </div>
          </div>

          {!selectedProject && (
            <div className="bg-white dark:bg-gray-800 border border-dashed border-gray-300 dark:border-gray-700 rounded-lg p-6 text-center text-sm text-gray-600 dark:text-gray-400">
              Select a project to view its AutoRefine results, execution logs, and final insights.
            </div>
          )}

          {selectedProject && (
            <>
              <div className="grid grid-cols-1 gap-3 mb-5 md:grid-cols-3">
                <div className="rounded-lg border border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-800 p-4 shadow-sm">
                  <p className="text-xs uppercase tracking-wide text-gray-500 dark:text-gray-400">Pipeline</p>
                  <p className="mt-2 text-sm font-semibold text-gray-900 dark:text-white">{pipelineStatusLabel}</p>
                </div>
                <div className="rounded-lg border border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-800 p-4 shadow-sm">
                  <p className="text-xs uppercase tracking-wide text-gray-500 dark:text-gray-400">AutoRefine Status</p>
                  <p className={`mt-2 text-sm font-semibold ${autoRefineStatusNormalized === 'success' ? 'text-green-600 dark:text-green-400' : 'text-gray-900 dark:text-white'}`}>{autoRefineStatus}</p>
                </div>
                <div className="rounded-lg border border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-800 p-4 shadow-sm">
                  <p className="text-xs uppercase tracking-wide text-gray-500 dark:text-gray-400">Execution Status</p>
                  <p className={`mt-2 text-sm font-semibold ${executionStatusDisplay.trim().toLowerCase() === 'success' ? 'text-green-600 dark:text-green-400' : 'text-gray-900 dark:text-white'}`}>{executionStatusDisplay}</p>
                </div>
              </div>

              <div className="mb-4 flex justify-end">
                <button
                  onClick={() => selectedProject && fetchPipelineData(selectedProject, { includeExecution: hasApprovedFinetuning, includeExecutionLog: hasApprovedFinetuning })}
                  disabled={isFetching || !selectedProject || (isExecutionSuccess && hasApprovedFinetuning)}
                  className="px-4 py-2 text-sm font-medium text-white bg-indigo-600 rounded-md shadow-sm hover:bg-indigo-700 disabled:bg-gray-400 disabled:text-gray-200 disabled:cursor-not-allowed transition-colors"
                >
                  {isFetching ? 'Processing...' : 'Load'}
                </button>
              </div>

              <section className="bg-white dark:bg-gray-800 border border-gray-200 dark:border-gray-700 rounded-lg shadow-sm p-5">
                <div className="flex flex-col gap-3 md:flex-row md:items-start md:justify-between">
                  <div>
                    <h2 className="text-lg font-semibold text-gray-900 dark:text-white">Pipeline Visualization</h2>
                    <p className="text-xs text-gray-600 dark:text-gray-400">
                      Review the selected pipeline graph before proceeding with finetuning.
                    </p>
                    {pipelineImageMeta?.updatedAt && (
                      <p className="text-[10px] text-gray-500 dark:text-gray-500 mt-1">
                        Last updated {new Date(pipelineImageMeta.updatedAt).toLocaleString()} ({pipelineImageMeta.fileName || 'pipeline.svg'})
                      </p>
                    )}
                  </div>
                  <div className="flex items-center gap-2 self-end md:self-auto">
                    <button
                      type="button"
                      onClick={handleOpenInsightsModal}
                      disabled={!insightsAvailable}
                      className={`px-3 py-1.5 text-xs font-semibold rounded-md shadow-sm transition-colors ${!insightsAvailable ? 'bg-gray-400 text-gray-200 cursor-not-allowed' : hasViewedInsights ? 'bg-green-600 hover:bg-green-700 text-white' : 'bg-red-600 hover:bg-red-700 text-white'}`}
                    >
                      View Insights
                    </button>
                    <button
                      type="button"
                      onClick={handleOpenParamsModal}
                      disabled={!paramsAvailable}
                      className={`px-3 py-1.5 text-xs font-semibold rounded-md shadow-sm transition-colors ${!paramsAvailable ? 'bg-gray-400 text-gray-200 cursor-not-allowed' : hasViewedParams ? 'bg-green-600 hover:bg-green-700 text-white' : 'bg-red-600 hover:bg-red-700 text-white'}`}
                    >
                      View Parameters
                    </button>
                  </div>
                </div>

                {pipelineImageError && (
                  <div className="mt-3 rounded-md border border-amber-200 dark:border-amber-700 bg-amber-50/70 dark:bg-amber-900/20 px-3 py-2 text-xs text-amber-700 dark:text-amber-200">
                    {pipelineImageError}
                  </div>
                )}

                <div className="mt-3 relative rounded-md border border-dashed border-gray-200 dark:border-gray-700 bg-gray-50 dark:bg-gray-900/40 p-3 flex items-center justify-center min-h-[200px]">
                  {pipelineSvgDataUri ? (
                    <button
                      type="button"
                      onClick={handleOpenPipelineImageModal}
                      className="group w-full h-full focus:outline-none"
                    >
                      <div className="relative">
                        <img
                          src={pipelineSvgDataUri}
                          alt="Pipeline visualization preview"
                          className="mx-auto max-h-56 rounded-md border border-gray-200 dark:border-gray-700 object-contain shadow-sm group-hover:shadow-md transition-shadow"
                        />
                        <div className="absolute inset-0 bg-black/30 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center text-white text-xs font-semibold rounded-md">
                          Click to open full-size
                        </div>
                      </div>
                    </button>
                  ) : (
                    <div className="text-center text-sm text-gray-500 dark:text-gray-400">
                      Pipeline image not generated yet.
                    </div>
                  )}
                </div>

                <div className="mt-3 flex items-center gap-2 text-[11px]">
                  <span
                    className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 border text-xs font-semibold ${hasViewedPipelineImage ? 'border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-700 dark:bg-emerald-900/30 dark:text-emerald-300' : 'border-blue-200 bg-blue-50 text-blue-700 dark:border-blue-700 dark:bg-blue-900/30 dark:text-blue-200'}`}
                  >
                    {hasViewedPipelineImage ? 'Pipeline image viewed (optional)' : 'Viewing the pipeline image is optional'}
                  </span>
                  {!hasViewedPipelineImage && pipelineSvgDataUri && (
                    <span className="text-gray-500 dark:text-gray-400">
                      Click the preview if you want a closer look at the visualization.
                    </span>
                  )}
                </div>
              </section>

              <div className="mt-6 grid grid-cols-1 gap-4 md:grid-cols-2">
                <section className="bg-white dark:bg-gray-800 border border-gray-200 dark:border-gray-700 rounded-lg shadow-sm p-5">
                  <div className="flex items-center justify-between mb-3">
                    <h2 className="text-lg font-semibold text-gray-900 dark:text-white">AutoRefine</h2>
                    <span className={`text-xs font-semibold px-2 py-1 rounded-full ${statusBadgeClass(autoRefineStatus)}`}>
                      {autoRefineStatus}
                    </span>
                  </div>
                  <div className="space-y-2 max-h-[50vh] overflow-y-auto">
                    {autoRefineLog.length === 0 ? (
                      <p className="text-sm text-gray-500 dark:text-gray-400">Awaiting updates...</p>
                    ) : (
                      <pre className="rounded-md border border-gray-100 dark:border-gray-700/60 bg-gray-50 dark:bg-gray-900/40 p-3 text-xs font-mono text-gray-800 dark:text-gray-200 whitespace-pre-wrap break-words">
                        {autoRefineLog}
                      </pre>
                    )}
                  </div>
                </section>

                <section className="bg-white dark:bg-gray-800 border border-gray-200 dark:border-gray-700 rounded-lg shadow-sm p-5">
                  <div className="flex items-center justify-between mb-3">
                    <h2 className="text-lg font-semibold text-gray-900 dark:text-white">Execution</h2>
                    <span className={`text-xs font-semibold px-2 py-1 rounded-full ${statusBadgeClass(executionStatusDisplay)}`}>
                      {executionStatusDisplay}
                    </span>
                  </div>
                  <div className="space-y-2 max-h-[50vh] overflow-y-auto">
                    {!hasAutoRefineSucceeded && (
                      <p className="text-sm text-gray-500 dark:text-gray-400">Execution will begin once AutoRefine finishes successfully.</p>
                    )}

                    {hasAutoRefineSucceeded && !hasApprovedFinetuning && (
                      <div className="rounded-md border border-amber-200 dark:border-amber-700 bg-amber-50/80 dark:bg-amber-900/30 p-4 text-sm text-amber-800 dark:text-amber-200">
                        <p className="mb-3">Please confirm the final parameters from AutoRefine to proceed with execution.</p>
                        <button
                          type="button"
                          onClick={handleApproveFinetuning}
                          className={`inline-flex items-center justify-center rounded-md px-3 py-1.5 text-xs font-semibold text-white shadow-sm transition-colors ${hasViewedInsights && hasViewedParams ? 'bg-indigo-600 hover:bg-indigo-700' : 'bg-red-600 hover:bg-red-700'}`}
                        >
                          Proceed with finetuning
                        </button>
                      </div>
                    )}

                    {hasApprovedFinetuning && hasAutoRefineSucceeded && isExecutionSuccess && executionLogAvailable && executionLog.length === 0 && (
                      <div className="rounded-md border border-blue-200 dark:border-blue-700 bg-blue-50/80 dark:bg-blue-900/30 p-4 text-sm text-blue-900 dark:text-blue-200">
                        Execution finished. Retrieving execution log...
                      </div>
                    )}

                    {hasApprovedFinetuning && hasAutoRefineSucceeded && executionLog.length === 0 && (!executionLogAvailable || executionStatusDisplay.trim().toLowerCase() !== 'success') && (
                      <p className="text-sm text-gray-500 dark:text-gray-400">Execution updates will appear here once available.</p>
                    )}

                    {hasApprovedFinetuning && executionLog.length > 0 && (
                      <pre className="rounded-md border border-gray-100 dark:border-gray-700/60 bg-gray-50 dark:bg-gray-900/40 p-3 text-xs font-mono text-gray-800 dark:text-gray-200 whitespace-pre-wrap break-words">
                        {executionLog}
                      </pre>
                    )}
                  </div>
                </section>
              </div>

              <div className="mt-6">
                {pipelineStatus === 'loading' && (
                  <div className="flex flex-col items-center gap-3 text-sm text-blue-900 dark:text-blue-200">
                    <div className="animate-spin rounded-full h-10 w-10 border-b-2 border-blue-500"></div>
                    <span>Pipeline processing in progress...</span>
                  </div>
                )}

                {pipelineStatus === 'idle' && (
                  <div className="text-center text-sm text-gray-500 dark:text-gray-400">
                    Waiting for pipeline execution to start
                  </div>
                )}

                {pipelineStatus === 'completed' && (
                  <div className="text-center text-sm text-green-600 dark:text-green-400">
                    Pipeline completed successfully
                  </div>
                )}

                {pipelineStatus === 'error' && (
                  <div className="text-center text-sm text-red-600 dark:text-red-400">
                    Pipeline encountered an error
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </main>

      {isPipelineImageModalOpen && pipelineSvgDataUri && (
        <div className="fixed inset-0 z-40 flex items-center justify-center bg-black/60 backdrop-blur-sm px-4 py-6" role="dialog" aria-modal="true">
          <div
            className="relative w-full max-w-5xl rounded-2xl border border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-900 shadow-2xl"
            onClick={handleClosePipelineImageModal}
          >
            <div className="flex items-center justify-between border-b border-gray-200 dark:border-gray-700 px-4 py-3">
              <div>
                <h3 className="text-sm font-semibold text-gray-900 dark:text-white">Pipeline Visualization</h3>
                <p className="text-[11px] text-gray-500 dark:text-gray-400">Drag to pan, use controls to zoom</p>
              </div>
              <button
                type="button"
                onClick={handleClosePipelineImageModal}
                className="rounded-full p-1 text-gray-500 hover:bg-gray-100 dark:text-gray-300 dark:hover:bg-gray-800"
                aria-label="Close pipeline visualization"
              >
                <span className="text-lg leading-none">×</span>
              </button>
            </div>

            <div className="flex flex-col gap-3 px-4 py-3" onClick={(event) => event.stopPropagation()}>
              <div className="flex items-center gap-2 self-end">
                <div className="inline-flex items-center rounded-md border border-gray-200 dark:border-gray-600 bg-gray-50 dark:bg-gray-800 shadow-sm">
                  <button
                    type="button"
                    onClick={handleModalZoomOut}
                    className="px-3 py-1.5 text-xs font-semibold text-gray-600 dark:text-gray-300 hover:bg-gray-100 dark:hover:bg-gray-700"
                  >
                    -
                  </button>
                  <span className="px-3 py-1.5 text-[11px] font-semibold text-gray-500 dark:text-gray-300 border-x border-gray-200 dark:border-gray-700">
                    {(pipelineImageScale * 100).toFixed(0)}%
                  </span>
                  <button
                    type="button"
                    onClick={handleModalZoomIn}
                    className="px-3 py-1.5 text-xs font-semibold text-gray-600 dark:text-gray-300 hover:bg-gray-100 dark:hover:bg-gray-700"
                  >
                    +
                  </button>
                </div>
                <button
                  type="button"
                  onClick={handleModalResetView}
                  className="px-3 py-1.5 text-[11px] font-semibold rounded-md bg-emerald-100 text-emerald-700 hover:bg-emerald-200 dark:bg-emerald-900/30 dark:text-emerald-300 dark:hover:bg-emerald-900/50"
                >
                  Reset view
                </button>
              </div>

              <div
                className="relative h-[65vh] rounded-lg border border-dashed border-gray-200 dark:border-gray-700 bg-gray-50 dark:bg-gray-900/40 overflow-hidden"
                onPointerDown={handleModalPointerDown}
                onPointerMove={handleModalPointerMove}
                onPointerUp={handleModalPointerUp}
                onPointerLeave={handleModalPointerUp}
                onPointerCancel={handleModalPointerUp}
                onDoubleClick={handleModalZoomIn}
              >
                <div className="absolute top-3 left-3 z-10 text-[11px] text-gray-600 dark:text-gray-300 bg-white/80 dark:bg-gray-900/70 px-2 py-1 rounded-md shadow-sm select-none">
                  Drag to pan · Double-click to zoom
                </div>
                <div className="absolute inset-0 flex items-center justify-center touch-none cursor-grab active:cursor-grabbing">
                  <div
                    className="select-none"
                    style={{
                      transform: `translate(${pipelineImagePan.x}px, ${pipelineImagePan.y}px) scale(${pipelineImageScale})`,
                      transformOrigin: 'center center',
                      transition: 'transform 90ms ease-out'
                    }}
                  >
                    <img
                      src={pipelineSvgDataUri}
                      alt="Pipeline visualization"
                      className="max-h-[160vh] max-w-[160vw] object-contain"
                      draggable={false}
                    />
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {isInsightsModalOpen && insightsAvailable && (
        <div
          className="fixed inset-0 z-40 flex items-center justify-center bg-black/60 backdrop-blur-sm px-4 py-6"
          role="dialog"
          aria-modal="true"
          onClick={handleCloseInsightsModal}
        >
          <div
            className="relative w-full max-w-3xl rounded-2xl border border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-900 shadow-2xl"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-gray-200 dark:border-gray-700 px-4 py-3">
              <div>
                <h3 className="text-sm font-semibold text-gray-900 dark:text-white">Pipeline Insights</h3>
                <p className="text-[11px] text-gray-500 dark:text-gray-400">Insights generated after the pipeline run.</p>
              </div>
              <button
                type="button"
                onClick={handleCloseInsightsModal}
                className="rounded-full p-1 text-gray-500 hover:bg-gray-100 dark:text-gray-300 dark:hover:bg-gray-800"
                aria-label="Close insights modal"
              >
                <span className="text-lg leading-none">×</span>
              </button>
            </div>

            <div className="px-4 py-4">
              <div className="prose prose-sm max-w-none dark:prose-invert prose-h2:text-primary prose-h3:text-primary h-[70vh] overflow-y-auto pr-2">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>
                  {insightsMarkdown || ''}
                </ReactMarkdown>
              </div>
            </div>
          </div>
        </div>
      )}

      {isParamsModalOpen && paramsAvailable && (
        <div
          className="fixed inset-0 z-40 flex items-center justify-center bg-black/60 backdrop-blur-sm px-4 py-6"
          role="dialog"
          aria-modal="true"
          onClick={handleCloseParamsModal}
        >
          <div
            className="relative w-full max-w-3xl rounded-2xl border border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-900 shadow-2xl"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-gray-200 dark:border-gray-700 px-4 py-3">
              <div>
                <h3 className="text-sm font-semibold text-gray-900 dark:text-white">Pipeline Parameters</h3>
                <p className="text-[11px] text-gray-500 dark:text-gray-400">Review the params.json collected from the pipeline.</p>
              </div>
              <button
                type="button"
                onClick={handleCloseParamsModal}
                className="rounded-full p-1 text-gray-500 hover:bg-gray-100 dark:text-gray-300 dark:hover:bg-gray-800"
                aria-label="Close parameters modal"
              >
                <span className="text-lg leading-none">×</span>
              </button>
            </div>

            <div className="px-4 py-4">
              <pre className="rounded-md border border-gray-200 dark:border-gray-700 bg-white/80 dark:bg-gray-900/60 p-3 text-xs font-mono text-gray-800 dark:text-gray-200 whitespace-pre-wrap break-words h-[70vh] overflow-y-auto">
                {paramsJson}
              </pre>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default ViewStatusPage
