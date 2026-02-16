// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.


import React, { createContext, useContext, useEffect, useRef, useState, useCallback, ReactNode } from 'react'
import { usePlanMessageStore } from '../hooks/usePlanMessageStore'

export type ConnectionStatus = 'connecting' | 'connected' | 'disconnected'

interface WebSocketMessage {
  type: string
  data?: any
  [key: string]: any
}

interface WebSocketContextType {
  connectionStatus: ConnectionStatus
  sendMessage: (message: any) => void
  reconnect: () => void
  subscribe: (handler: (message: WebSocketMessage) => void) => () => void
  getPlanMessages: () => WebSocketMessage[]
}

const WebSocketContext = createContext<WebSocketContextType | undefined>(undefined)

export const useWebSocketContext = () => {
  const context = useContext(WebSocketContext)
  if (!context) {
    throw new Error('useWebSocketContext must be used within a WebSocketProvider')
  }
  return context
}

interface WebSocketProviderProps {
  children: ReactNode
}

export const WebSocketProvider: React.FC<WebSocketProviderProps> = ({ children }) => {
  const wsRef = useRef<WebSocket | null>(null)
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>('disconnected')
  const messageHandlersRef = useRef<Set<(message: WebSocketMessage) => void>>(new Set())
  const mountedRef = useRef<boolean>(false)
  const { addMessage, getMessages, clearMessages } = usePlanMessageStore()

  const connect = useCallback(() => {
    if (wsRef.current) {
      console.log('[WebSocket] Already connected or connecting, skipping...')
      return
    }

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const hostname = window.location.hostname
    const port = window.location.port
    
    // Use the same host and port as the current page, with /ws endpoint
    const wsUrl = `${protocol}//${hostname}:${port}/ws`
    
    console.log(`[WebSocket] Connecting to: ${wsUrl}`)
    setConnectionStatus('connecting')
    
    const ws = new WebSocket(wsUrl)
    wsRef.current = ws

    ws.onopen = () => {
      if (!mountedRef.current) return
      console.log('[WebSocket] Connected successfully')
      setConnectionStatus('connected')
    }

    ws.onmessage = (event) => {
      if (!mountedRef.current) return
      try {
        const message = JSON.parse(event.data)
        if (message.type === 'pong' || message.type === 'ping' || message.type === 'connected') {
          console.log(`[WebSocket] Received: ${message.type}`)
          return
        }
        
        console.log(`[WebSocket] Message received:`, message.type)
        addMessage(message)
        
        messageHandlersRef.current.forEach(handler => {
          try {
            handler(message)
          } catch (error) {
            console.error('Error in message handler:', error)
          }
        })
      } catch (error) {
        console.error('Failed to parse WebSocket message:', error)
      }
    }

    ws.onerror = (error) => {
      if (!mountedRef.current) return
      console.error('[WebSocket] Connection error:', error)
      setConnectionStatus('disconnected')
    }

    ws.onclose = (event) => {
      if (!mountedRef.current) return
      console.log('[WebSocket] Connection closed', event.code, event.reason)
      setConnectionStatus('disconnected')
      wsRef.current = null
    }
  }, [addMessage])

  useEffect(() => {
    mountedRef.current = true
    connect()
    return () => {
      mountedRef.current = false
      if (wsRef.current) {
        wsRef.current.close()
        wsRef.current = null
      }
      clearMessages()
    }
  }, [connect, clearMessages])

  const sendMessage = useCallback((message: any) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(message))
    }
  }, [])

  const reconnect = useCallback(() => {
    console.log('[WebSocket] Manual reconnect triggered')

    if (wsRef.current) {
      console.log('[WebSocket] Closing existing connection...')
      wsRef.current.close()
      wsRef.current = null
    }

    setTimeout(() => {
      console.log('[WebSocket] Attempting reconnection...')
      connect()
    }, 500)
  }, [connect])

  const getPlanMessages = useCallback(() => {
    return getMessages()
  }, [getMessages])

  const subscribe = useCallback((handler: (message: WebSocketMessage) => void) => {
    messageHandlersRef.current.add(handler)
    return () => {
      messageHandlersRef.current.delete(handler)
    }
  }, [])

  const contextValue: WebSocketContextType = {
    connectionStatus,
    sendMessage,
    reconnect,
    subscribe,
    getPlanMessages
  }

  return (
    <WebSocketContext.Provider value={contextValue}>
      {children}
    </WebSocketContext.Provider>
  )
}