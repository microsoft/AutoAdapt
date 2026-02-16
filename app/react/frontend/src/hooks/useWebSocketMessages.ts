// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.


import { useEffect, useCallback } from 'react'
import { useWebSocketContext } from '../context/WebSocketContext'

interface UseWebSocketMessagesOptions {
  onMessage: (message: any) => void
}

export const useWebSocketMessages = ({ onMessage }: UseWebSocketMessagesOptions) => {
  const { connectionStatus, sendMessage, reconnect, subscribe } = useWebSocketContext()

  const handleMessage = useCallback((message: any) => {
    onMessage(message)
  }, [onMessage])

  useEffect(() => {
    const unsubscribe = subscribe(handleMessage)
    return unsubscribe
  }, [subscribe, handleMessage])

  return {
    connectionStatus,
    sendMessage,
    reconnect
  }
}