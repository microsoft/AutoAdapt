// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.


import { useRef, useCallback } from 'react'

interface StoredMessage {
  type: string
  data: any
  timestamp: number
}

export const usePlanMessageStore = () => {
  const messagesRef = useRef<StoredMessage[]>([])

  const addMessage = useCallback((message: StoredMessage) => {
    if (message.type === 'plan_update') {
      messagesRef.current.push(message)
    }
  }, [])

  const getMessages = useCallback(() => {
    return [...messagesRef.current]
  }, [])

  const clearMessages = useCallback(() => {
    messagesRef.current = []
  }, [])

  return { addMessage, getMessages, clearMessages }
}