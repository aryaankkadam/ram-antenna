"use client";

import { Fragment } from "react";

function renderInline(line: string) {
  const parts = line.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={idx}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code key={idx} className="mono" style={{ fontSize: "0.9em", padding: "1px 4px", borderRadius: 4, background: "rgba(0,0,0,0.07)" }}>
          {part.slice(1, -1)}
        </code>
      );
    }
    return <Fragment key={idx}>{part}</Fragment>;
  });
}

export function ChatFormattedText({ text }: { text: string }) {
  const blocks = text.split(/\n{2,}/);
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8, lineHeight: 1.55 }}>
      {blocks.map((block, bIdx) => {
        const lines = block.split("\n");
        return (
          <div key={bIdx} style={{ display: "flex", flexDirection: "column", gap: 3 }}>
            {lines.map((line, lIdx) => (
              <p key={lIdx} style={{ margin: 0 }}>
                {renderInline(line)}
              </p>
            ))}
          </div>
        );
      })}
    </div>
  );
}
