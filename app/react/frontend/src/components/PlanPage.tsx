// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.


import React, { useEffect, useState, useRef, useCallback } from 'react'
import { useWebSocketMessages } from '../hooks/useWebSocketMessages'
import { useWebSocketContext } from '../context/WebSocketContext'
import ConnectionStatus from './ConnectionStatus'
import MessageRenderer from './MessageRenderer'

interface PlanPageProps {
  onNavigateHome: () => void
  onNavigateToNewInstance: () => void
  onNavigateToPipeline: (pipelineName: string) => void
  projectName: string
}

interface Message {
  id: string
  content: any
  source: string
  ui_type: string
  timestamp: number
  [key: string]: any
}

const PlanPage: React.FC<PlanPageProps> = ({ 
  projectName,
  onNavigateToPipeline
}) => {
  const [messages, setMessages] = useState<Message[]>([])
  const [planStatus, setPlanStatus] = useState<'idle' | 'loading' | 'completed' | 'error'>('idle')
  const [isPipelineGenerating, setIsPipelineGenerating] = useState(false)
  const [planSvgDataUri, setPlanSvgDataUri] = useState<string | null>(null)
  const [planImageMeta, setPlanImageMeta] = useState<{ fileName?: string | null; updatedAt?: string | null } | null>(null)
  const [planImageError, setPlanImageError] = useState<string | null>(null)
  const [isPlanImageModalOpen, setIsPlanImageModalOpen] = useState(false)
  const [hasViewedPlanImage, setHasViewedPlanImage] = useState(false)
  const [planImageScale, setPlanImageScale] = useState(1)
  const [planImagePan, setPlanImagePan] = useState<{ x: number; y: number }>({ x: 0, y: 0 })
  const isModalPanningRef = useRef(false)
  const modalPanStartRef = useRef<{ x: number; y: number; originX: number; originY: number } | null>(null)
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const messagesContainerRef = useRef<HTMLDivElement>(null)
  const isAtBottomRef = useRef(true)
  const [isAtBottom, setIsAtBottom] = useState(true)
  const { getPlanMessages } = useWebSocketContext()

  const scrollToBottom = useCallback((behavior: ScrollBehavior = 'smooth') => {
    messagesEndRef.current?.scrollIntoView({ behavior, block: 'end' })
  }, [])

  const loadStoredMessages = useCallback(() => {
    const storedMessages = getPlanMessages()
    const processedMessages: Message[] = []

    storedMessages.forEach((wsMessage) => {
      if (wsMessage.type === 'plan_update') {
        const updateData = wsMessage.data
        
        if (updateData.update_type === 'message') {
          const newMessage: Message = {
            id: `${Date.now()}-${Math.random()}`,
            ...updateData,
            timestamp: wsMessage.timestamp || Date.now()
          }
          processedMessages.push(newMessage)
        } else if (updateData.update_type === 'status') {
          setPlanStatus('loading')
        } else if (updateData.update_type === 'complete') {
          setPlanStatus('completed')
        } else if (updateData.update_type === 'error') {
          setPlanStatus('error')
        }
      }
    })

    setMessages(processedMessages)
    if (processedMessages.length > 0 && isAtBottomRef.current) {
      requestAnimationFrame(() => scrollToBottom('auto'))
    }
  }, [getPlanMessages])

  const handleWebSocketMessage = useCallback((message: any) => {
    if (message.type === 'plan_update') {
      const updateData = message.data
      
      if (updateData.update_type === 'message') {
        const newMessage: Message = {
          id: `${Date.now()}-${Math.random()}`,
          ...updateData,
          timestamp: message.timestamp || Date.now()
        }
        setMessages(prev => [...prev, newMessage])
        if (isAtBottomRef.current) {
          requestAnimationFrame(() => scrollToBottom())
        }
      } else if (updateData.update_type === 'status') {
        setPlanStatus('loading')
      } else if (updateData.update_type === 'complete') {
        setPlanStatus('completed')
      } else if (updateData.update_type === 'error') {
        setPlanStatus('error')
      }
    }
  }, [])

  useWebSocketMessages({
    onMessage: handleWebSocketMessage
  })

  useEffect(() => {
    if (projectName) {
      setPlanStatus('idle')
      loadStoredMessages()
      requestAnimationFrame(() => scrollToBottom('auto'))
    }
  }, [projectName, loadStoredMessages, scrollToBottom])

  useEffect(() => {
    isAtBottomRef.current = isAtBottom
  }, [isAtBottom])

  const handleScroll = useCallback((event: React.UIEvent<HTMLDivElement>) => {
    const target = event.currentTarget
    const threshold = 24
    const nearBottom = target.scrollHeight - target.scrollTop - target.clientHeight <= threshold
    setIsAtBottom(nearBottom)
  }, [])

  const handleScrollToLatest = useCallback(() => {
    scrollToBottom('smooth')
    setIsAtBottom(true)
  }, [scrollToBottom])

  const handleOpenPlanImageModal = useCallback(() => {
    if (!planSvgDataUri) return
    setPlanImageScale(1)
    setPlanImagePan({ x: 0, y: 0 })
    setIsPlanImageModalOpen(true)
    setHasViewedPlanImage(true)
    setPlanImageError(null)
  }, [planSvgDataUri])

  const handleClosePlanImageModal = useCallback(() => {
    setIsPlanImageModalOpen(false)
    isModalPanningRef.current = false
    modalPanStartRef.current = null
  }, [])

  const clampModalScale = useCallback((value: number) => {
    return Math.min(4, Math.max(0.5, value))
  }, [])

  const handleModalZoomChange = useCallback((delta: number) => {
    setPlanImageScale(prev => clampModalScale(prev + delta))
  }, [clampModalScale])

  const handleModalZoomIn = useCallback(() => {
    handleModalZoomChange(0.25)
  }, [handleModalZoomChange])

  const handleModalZoomOut = useCallback(() => {
    handleModalZoomChange(-0.25)
  }, [handleModalZoomChange])

  const handleModalResetView = useCallback(() => {
    setPlanImageScale(1)
    setPlanImagePan({ x: 0, y: 0 })
  }, [])

  const handleModalPointerDown = useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    if (!planSvgDataUri) return
    const element = event.currentTarget
    event.preventDefault()
    element.setPointerCapture(event.pointerId)
    isModalPanningRef.current = true
    modalPanStartRef.current = {
      x: event.clientX,
      y: event.clientY,
      originX: planImagePan.x,
      originY: planImagePan.y
    }
  }, [planSvgDataUri, planImagePan])

  const handleModalPointerMove = useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    if (!isModalPanningRef.current || !modalPanStartRef.current) return
    const { x, y, originX, originY } = modalPanStartRef.current
    const deltaX = event.clientX - x
    const deltaY = event.clientY - y
    setPlanImagePan({ x: originX + deltaX, y: originY + deltaY })
  }, [])

  const handleModalPointerUp = useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId)
    }
    isModalPanningRef.current = false
    modalPanStartRef.current = null
  }, [])

  const resetPlanVisualizationState = useCallback(() => {
    setPlanSvgDataUri(null)
    setPlanImageMeta(null)
    setPlanImageError(null)
    setHasViewedPlanImage(false)
    setPlanImageScale(1)
    setPlanImagePan({ x: 0, y: 0 })
    setIsPlanImageModalOpen(false)
  }, [])

  const fetchPlanVisualization = useCallback(async () => {
    if (!projectName) return

    try {
      setPlanImageError(null)
      const response = await fetch(`/api/get_plan_artifacts/${encodeURIComponent(projectName)}`)

      if (!response.ok) {
        const errorText = await response.text()
        throw new Error(`Failed to load plan visualization (${response.status}): ${errorText}`)
      }

      const data = await response.json()

      if (!data?.plan_svg) {
        setPlanSvgDataUri(null)
        setPlanImageMeta({ fileName: null, updatedAt: null })
        return
      }

      setPlanSvgDataUri(data.plan_svg)
      setPlanImageMeta({ fileName: data.file_name, updatedAt: data.updated_at })
    } catch (error) {
      console.error('Error fetching plan visualization:', error)
      setPlanImageError(error instanceof Error ? error.message : 'Unknown error while loading plan visualization')
    }
  }, [projectName])

  useEffect(() => {
    if (projectName) {
      setPlanStatus('idle')
      loadStoredMessages()
      requestAnimationFrame(() => scrollToBottom('auto'))
    }
  }, [projectName, loadStoredMessages, scrollToBottom])

  useEffect(() => {
    isAtBottomRef.current = isAtBottom
  }, [isAtBottom])

  useEffect(() => {
    resetPlanVisualizationState()
  }, [projectName, resetPlanVisualizationState])

  useEffect(() => {
    if (planStatus !== 'completed') return

    const systemContent = 'The above is the pipeline configuration selected by the system. Please confirm to proceed with execution of AutoRefine to futher refine the parameters.'
    const hasSystemMessage = messages.some(
      (msg) => msg.source === 'SYSTEM' && msg.content === systemContent
    )

    if (!hasSystemMessage) {
      const systemMessage: Message = {
        id: `system-${Date.now()}`,
        content: systemContent,
        source: 'SYSTEM',
        ui_type: 'text',
        timestamp: Date.now()
      }

      setMessages((prev) => [...prev, systemMessage])

      if (isAtBottomRef.current) {
        requestAnimationFrame(() => scrollToBottom())
      }
    }
  }, [planStatus, messages, scrollToBottom])

  const handleGeneratePipeline = async () => {
    if (!projectName) return

    if (planSvgDataUri && !hasViewedPlanImage) {
      setPlanImageError('Please open the plan visualization at least once before continuing to AutoRefine.')
      return
    }

    setIsPipelineGenerating(true)
    try {
      const response = await fetch(`/api/pipeline/${encodeURIComponent(projectName)}`, {
        method: 'GET',
        headers: {
          'Content-Type': 'application/json',
        },
      })
      
      if (!response.ok) {
        const errorText = await response.text()
        throw new Error(`Pipeline generation error (${response.status}): ${errorText}`)
      }

      const result = await response.json()
      
      if (!result.success) {
        throw new Error(result.error || 'Failed to start pipeline generation')
      }
      
      onNavigateToPipeline(projectName)
      
    } catch (error) {
      console.error('Error calling pipeline API:', error)
      alert(`Error starting pipeline generation: ${error instanceof Error ? error.message : 'Unknown error'}`)
    } finally {
      setIsPipelineGenerating(false)
    }
  }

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
            <div className="flex items-center gap-2">
              <ConnectionStatus />
            </div>
          </div>
        </div>
      </header>

      <main className="flex-1 overflow-y-auto">
        <div className="mx-auto max-w-4xl px-4 py-5">
          <div className="flex items-center text-xs mb-3">
            <span className="font-medium text-gray-500 dark:text-gray-400">Home</span>
            <span className="mx-2 text-gray-400 dark:text-gray-500">/</span>
            <span className="font-medium text-gray-500 dark:text-gray-400">New Instance</span>
            <span className="mx-2 text-gray-400 dark:text-gray-500">/</span>
            <span className="font-medium text-gray-900 dark:text-white">Plan</span>
          </div>

          <div className="text-center mb-5">
            <h1 className="text-2xl font-bold text-gray-900 dark:text-white">
              Plan for <span className="text-primary">{projectName || 'Unnamed Project'}</span>
            </h1>
            <p className="text-xs text-gray-600 dark:text-gray-400 mt-1">
              Review and configure your execution plan below
            </p>
          </div>

          <div className="space-y-4">
            <section className="bg-white dark:bg-gray-800 rounded-lg border border-gray-200 dark:border-gray-700 shadow-sm p-4">
              <div className="flex flex-col gap-3 md:flex-row md:items-start md:justify-between">
                <div>
                  <h2 className="text-lg font-semibold text-gray-900 dark:text-white">Plan Visualization</h2>
                  <p className="text-xs text-gray-600 dark:text-gray-400">
                    Review the generated plan graph before moving forward with AutoRefine.
                  </p>
                  {planImageMeta?.updatedAt && (
                    <p className="text-[10px] text-gray-500 dark:text-gray-500 mt-1">
                      Last updated {new Date(planImageMeta.updatedAt).toLocaleString()} ({planImageMeta.fileName || 'plan.svg'})
                    </p>
                  )}
                </div>
                <div className="flex items-center gap-2 self-end md:self-auto">
                  <button
                    type="button"
                    onClick={fetchPlanVisualization}
                    className="px-3 py-1.5 text-xs font-medium rounded-md border border-gray-300 dark:border-gray-600 text-gray-700 dark:text-gray-200 hover:bg-gray-100 dark:hover:bg-gray-700 transition-colors"
                  >
                    Refresh Image
                  </button>
                </div>
              </div>

              {planImageError && (
                <div className="mt-3 rounded-md border border-red-200 dark:border-red-700 bg-red-50/80 dark:bg-red-900/30 px-3 py-2 text-xs text-red-700 dark:text-red-300">
                  {planImageError}
                </div>
              )}

              <div className="mt-3 relative rounded-md border border-dashed border-gray-200 dark:border-gray-700 bg-gray-50 dark:bg-gray-900/40 p-3 flex items-center justify-center min-h-[160px]">
                {planSvgDataUri ? (
                  <button
                    type="button"
                    onClick={handleOpenPlanImageModal}
                    className="group w-full h-full focus:outline-none"
                  >
                    <div className="relative">
                      <img
                        src={planSvgDataUri}
                        alt="Plan visualization preview"
                        className="mx-auto max-h-56 rounded-md border border-gray-200 dark:border-gray-700 object-contain shadow-sm group-hover:shadow-md transition-shadow"
                      />
                      <div className="absolute inset-0 bg-black/30 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center text-white text-xs font-semibold rounded-md">
                        Click to open full-size
                      </div>
                    </div>
                  </button>
                ) : (
                  <div className="text-center text-sm text-gray-500 dark:text-gray-400">
                    Plan image not generated yet.
                  </div>
                )}
              </div>

              <div className="mt-3 flex items-center gap-2 text-[11px]">
                <span
                  className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 border text-xs font-semibold ${hasViewedPlanImage ? 'border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-700 dark:bg-emerald-900/30 dark:text-emerald-300' : 'border-amber-200 bg-amber-50 text-amber-700 dark:border-amber-700 dark:bg-amber-900/30 dark:text-amber-300'}`}
                >
                  {hasViewedPlanImage ? 'Plan image viewed' : 'Please view the plan image before continuing'}
                </span>
                {!hasViewedPlanImage && planSvgDataUri && (
                  <span className="text-gray-500 dark:text-gray-400">
                    Opening the image modal unlocks AutoRefine.
                  </span>
                )}
              </div>
            </section>

            <div className="relative bg-white dark:bg-gray-800 rounded-lg border border-gray-200 dark:border-gray-700 shadow-sm min-h-[calc(100vh-200px)]">
              {planStatus === 'loading' && (
                <div className="border-b border-blue-200 dark:border-blue-800 bg-blue-50/80 dark:bg-blue-900/30 px-4 py-3">
                  <div className="flex items-center gap-3 text-sm font-medium text-blue-900 dark:text-blue-200">
                    <div className="animate-spin rounded-full h-5 w-5 border-b-2 border-blue-500"></div>
                    Plan execution in progress...
                  </div>
                </div>
              )}

              <div
                ref={messagesContainerRef}
                onScroll={handleScroll}
                className="relative h-[calc(100vh-220px)] overflow-y-auto p-4 space-y-4"
              >
                {messages.length === 0 && planStatus === 'idle' && (
                  <div className="text-center text-gray-500 dark:text-gray-400 py-12">
                    <span className="material-symbols-outlined text-5xl mb-3 block">description</span>
                    <p className="text-sm">Waiting to start plan generation...</p>
                    <p className="text-xs mt-2">Connect WebSocket and trigger plan execution via API</p>
                  </div>
                )}

                {messages.length === 0 && planStatus === 'loading' && (
                  <div className="text-center text-gray-500 dark:text-gray-400 py-12">
                    <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-500 mx-auto mb-4"></div>
                    <p className="text-sm">Generating plan...</p>
                  </div>
                )}

                {messages.map((msg) => (
                  <div key={msg.id} className="animate-fade-in mb-4">
                    <div className="bg-gray-50 dark:bg-gray-750 rounded-xl p-4 border border-gray-200 dark:border-gray-600 shadow-sm hover:shadow-md transition-shadow">
                      <div className="text-xs text-gray-500 dark:text-gray-400 mb-3 flex items-center gap-2">
                        <span className="w-2 h-2 bg-blue-500 rounded-full"></span>
                        {new Date(msg.timestamp).toLocaleTimeString()}
                      </div>
                      <MessageRenderer message={msg} />
                    </div>
                  </div>
                ))}

                {planStatus === 'completed' && (
                  <div className="flex flex-col items-center gap-2 pt-6 pb-2">
                    <button
                      onClick={handleGeneratePipeline}
                      disabled={isPipelineGenerating}
                      className="px-5 py-2.5 text-sm font-semibold text-white bg-blue-600 rounded-md shadow-sm hover:bg-blue-700 disabled:bg-gray-400 disabled:text-gray-200 disabled:cursor-not-allowed transition-colors"
                    >
                      Proceed with AutoRefine
                    </button>
                    {planSvgDataUri && !hasViewedPlanImage && (
                      <p className="text-[11px] text-amber-600 dark:text-amber-300 text-center">
                        View the plan visualization before proceeding.
                      </p>
                    )}
                  </div>
                )}

                <div ref={messagesEndRef} />
              </div>

              {!isAtBottom && (
                <div className="absolute bottom-2 right-4">
                  <button
                    onClick={handleScrollToLatest}
                    className="px-3 py-2 text-xs font-medium bg-blue-600 text-white rounded-full shadow-lg hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-blue-500"
                  >
                    Scroll to latest
                  </button>
                </div>
              )}
            </div>
          </div>
        </div>
      </main>

      {isPlanImageModalOpen && planSvgDataUri && (
        <div className="fixed inset-0 z-40 flex items-center justify-center bg-black/60 backdrop-blur-sm px-4 py-6" role="dialog" aria-modal="true">
          <div
            className="relative w-full max-w-5xl rounded-2xl border border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-900 shadow-2xl"
            onClick={handleClosePlanImageModal}
          >
            <div className="flex items-center justify-between border-b border-gray-200 dark:border-gray-700 px-4 py-3">
              <div>
                <h3 className="text-sm font-semibold text-gray-900 dark:text-white">Plan Visualization</h3>
                <p className="text-[11px] text-gray-500 dark:text-gray-400">Drag to pan, use controls to zoom</p>
              </div>
              <button
                type="button"
                onClick={handleClosePlanImageModal}
                className="rounded-full p-1 text-gray-500 hover:bg-gray-100 dark:text-gray-300 dark:hover:bg-gray-800"
                aria-label="Close plan visualization"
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
                    {(planImageScale * 100).toFixed(0)}%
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
                      transform: `translate(${planImagePan.x}px, ${planImagePan.y}px) scale(${planImageScale})`,
                      transformOrigin: 'center center',
                      transition: 'transform 90ms ease-out'
                    }}
                  >
                    <img
                      src={planSvgDataUri}
                      alt="Plan visualization"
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
    </div>
  )
}

export default PlanPage