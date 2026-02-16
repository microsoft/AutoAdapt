// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.


import React from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import rehypeRaw from 'rehype-raw'
import type { Components } from 'react-markdown'

interface Message {
  id: string
  content: any
  source: string
  ui_type: string
  timestamp: number
  [key: string]: any
}

type CodeProps = React.HTMLAttributes<HTMLElement> & { inline?: boolean }

const markdownComponents: Components = {
  code({ inline, className, children, ...props }: CodeProps) {
    if (inline || !className) {
      return (
        <code className="px-1.5 py-0.5 rounded bg-gray-100 dark:bg-gray-900 text-xs font-mono text-blue-600 dark:text-blue-300">
          {children}
        </code>
      )
    }
    return (
      <pre className="overflow-x-auto whitespace-pre-wrap break-words bg-gray-900 text-gray-100 p-3 rounded-md text-xs">
        <code className={className} {...props}>
          {children}
        </code>
      </pre>
    )
  },
  a({ children, href, ...props }) {
    return (
      <a
        href={href}
        target="_blank"
        rel="noopener noreferrer"
        className="text-blue-600 dark:text-blue-400 hover:underline"
        {...props}
      >
        {children}
      </a>
    )
  },
  p({ children, ...props }) {
    return (
      <p className="my-2 whitespace-pre-wrap" {...props}>
        {children}
      </p>
    )
  },
  ul({ children, ...props }) {
    return (
      <ul className="list-disc list-outside ml-5 my-2 space-y-1" {...props}>
        {children}
      </ul>
    )
  },
  ol({ children, ...props }) {
    return (
      <ol className="list-decimal list-outside ml-5 my-2 space-y-1" {...props}>
        {children}
      </ol>
    )
  },
  table({ children, ...props }) {
    return (
      <div className="overflow-x-auto my-3">
        <table className="min-w-full border border-gray-300 dark:border-gray-700 text-xs" {...props}>
          {children}
        </table>
      </div>
    )
  },
  th({ children, ...props }) {
    return (
      <th className="border border-gray-300 dark:border-gray-700 bg-gray-100 dark:bg-gray-900 px-3 py-2 text-left" {...props}>
        {children}
      </th>
    )
  },
  td({ children, ...props }) {
    return (
      <td className="border border-gray-300 dark:border-gray-700 px-3 py-2 align-top" {...props}>
        {children}
      </td>
    )
  }
}

interface MessageRendererProps {
  message: Message
}

const MessageRenderer: React.FC<MessageRendererProps> = ({ message }) => {
  const { ui_type, content, source } = message

  const safeContent = (value: any): string => {
    if (value === null || value === undefined) return ''
    if (typeof value === 'string') return value
    if (typeof value === 'object') return JSON.stringify(value, null, 2)
    return String(value)
  }

  switch (ui_type) {
    case 'text':
      return (
        <div className="bg-white dark:bg-gray-800 rounded-lg p-3 border-l-4 border-gray-400">
          {source && <div className="font-semibold text-blue-600 dark:text-blue-400 text-xs mb-1">{source}</div>}
          <div className="text-sm text-gray-800 dark:text-gray-200 break-words overflow-wrap-anywhere">
            {safeContent(content)}
          </div>
        </div>
      )

    case 'markdown':
      return (
        <div className="bg-white dark:bg-gray-800 rounded-lg p-3 border-l-4 border-blue-500">
          {source && <div className="font-semibold text-blue-600 dark:text-blue-400 text-xs mb-2">{source}</div>}
          <div className="prose prose-sm dark:prose-invert max-w-none break-words">
            <ReactMarkdown
              className="whitespace-pre-wrap break-words"
              remarkPlugins={[[remarkGfm, { singleTilde: false }]]}
              rehypePlugins={[rehypeRaw]}
              components={markdownComponents}
            >
              {safeContent(content)}
            </ReactMarkdown>
          </div>
        </div>
      )

    case 'agent':
      return (
        <div className="flex items-start gap-3 bg-purple-50 dark:bg-purple-900/20 border border-purple-300 dark:border-purple-700 rounded-lg p-3">
          <span className="text-2xl">{message.icon || '👤'}</span>
          <div className="flex-1 min-w-0">
            {source && <div className="font-semibold text-purple-700 dark:text-purple-300">{source}</div>}
            <div className="text-sm text-gray-700 dark:text-gray-300 break-words overflow-wrap-anywhere">{safeContent(content)}</div>
          </div>
        </div>
      )

    default:
      return (
        <div className="bg-white dark:bg-gray-800 rounded-lg p-3 border-l-4 border-gray-400">
          {source && <div className="font-semibold text-gray-600 dark:text-gray-400 text-xs mb-1">{source}</div>}
          <div className="text-sm text-gray-800 dark:text-gray-200 whitespace-pre-wrap break-words">
            {safeContent(content)}
          </div>
        </div>
      )
  }
}

export default MessageRenderer