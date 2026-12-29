import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { MetricValue } from "../components/MetricValue";

describe("MetricValue", () => {
  it("renders N/A badge with Not measured title for null, undefined, NaN, and Infinity", () => {
    const { rerender } = render(<MetricValue value={null} format="percent" />);
    const naBadge = screen.getByText("N/A");
    expect(naBadge).toBeInTheDocument();
    expect(naBadge).toHaveAttribute("title", "Not measured");

    rerender(<MetricValue value={undefined} format="number" decimals={2} />);
    expect(screen.getByText("N/A")).toHaveAttribute("title", "Not measured");

    rerender(<MetricValue value={Number.NaN} format="currency" />);
    expect(screen.getByText("N/A")).toHaveAttribute("title", "Not measured");

    rerender(<MetricValue value={Number.POSITIVE_INFINITY} format="ms" />);
    expect(screen.getByText("N/A")).toHaveAttribute("title", "Not measured");
  });

  it("distinguishes explicit zero from missing values across formats", () => {
    const { rerender } = render(<MetricValue value={0} format="percent" />);
    expect(screen.getByText("0.0%")).toBeInTheDocument();
    expect(screen.queryByText("N/A")).not.toBeInTheDocument();

    rerender(<MetricValue value={0} format="number" decimals={2} />);
    expect(screen.getByText("0.00")).toBeInTheDocument();

    rerender(<MetricValue value={0} format="currency" decimals={4} />);
    expect(screen.getByText("$0.0000")).toBeInTheDocument();

    rerender(<MetricValue value={0} format="ms" decimals={1} />);
    expect(screen.getByText("0.0 ms")).toBeInTheDocument();

    rerender(<MetricValue value={0} format="integer" />);
    expect(screen.getByText("0")).toBeInTheDocument();
  });

  it("formats signed absolute and relative deltas accurately", () => {
    const { rerender } = render(<MetricValue value={0.125} format="delta" decimals={3} />);
    expect(screen.getByText("+0.125")).toBeInTheDocument();

    rerender(<MetricValue value={-0.05} format="delta" decimals={3} />);
    expect(screen.getByText("-0.050")).toBeInTheDocument();

    rerender(<MetricValue value={0.258} format="relative_delta" decimals={1} />);
    expect(screen.getByText("+25.8%")).toBeInTheDocument();
  });
});
