// Deterministic child-process failures without modifying the Python extractor.
const chunks = [];
process.stdin.on("data", chunk => chunks.push(chunk));
process.stdin.on("end", () => {
  const mode = Buffer.concat(chunks).toString("utf8");
  switch (mode) {
    case "timeout":
      setInterval(() => {}, 1000);
      break;
    case "invalid-json":
      process.stdout.write("not json");
      break;
    case "invalid-shape":
      process.stdout.write('{"variables":[{"variable":"X","inj":1,"area":123}]}');
      break;
    case "diagnostic-error":
      process.stderr.write('PDF library warning\n{"detail":"Unsupported table layout."}\n');
      process.exitCode = 1;
      break;
    case "large-output":
      process.stdout.write("x".repeat(10 * 1024 * 1024 + 1));
      break;
    default:
      process.stdout.write('{"variables":[{"variable":"Standard é","inj":1,"area":"123.4500"}]}');
  }
});
