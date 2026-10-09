import { useState, useRef } from "react";
import { UploadCloud, FileText, Trash2 } from "lucide-react";
import toast from "react-hot-toast";
import { extractPdf, saveReports } from "../api/reports.js";
import Navbar from "../components/Navbar.jsx";
const UploadPage = () => {

    const [selectedFiles, setSelectedFiles] = useState([]);
    const [isDragActive, setIsDragActive] = useState(false);
    const [isUploading, setIsUploading] = useState(false);
    const [isSaving, setIsSaving] = useState(false);
    const [extractedReports, setExtractedReports] = useState([]);
    const fileInputRef = useRef(null);

    const triggerFileSelect = () => {
        if (!isUploading && !isSaving) fileInputRef.current?.click();
    };
    const handleFileChange = (e) => {
        if (e.target.files) {
        addFiles(Array.from(e.target.files));
        e.target.value = "";
        }
    };

    const addFiles = (newFiles) => {
      if (isUploading || isSaving) return;
      const validFiles = [];

      newFiles.forEach((file) => {
        const isPdf = file.name.toLowerCase().endsWith(".pdf") &&
          (!file.type || ["application/pdf", "application/octet-stream"].includes(file.type));
        if (!isPdf) {
          toast.error(`${file.name}: Only PDFs allowed.`);
        } else if (file.size === 0) {
          toast.error(`${file.name}: The file is empty.`);
        } else if (file.size > 5 * 1024 * 1024) {
          toast.error(`${file.name}: The PDF must be 5 MB or smaller.`);
        } else {
          validFiles.push(file);
        }
      });

      if (validFiles.length > 0) {
        const combined = [...selectedFiles, ...validFiles];
        if (combined.length > 5) {
          toast.error("Maximum 5 dissolution reports allowed.");
        }
        setSelectedFiles(combined.slice(0, 5));
        setExtractedReports([]);
      }
    };

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setIsDragActive(true);
    } else if (e.type === "dragleave") {
      setIsDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      addFiles(Array.from(e.dataTransfer.files));
    }
  };

  const removeFile = (index) => {
    if (isUploading || isSaving) return;
    setSelectedFiles((prev) => prev.filter((_, i) => i !== index));
    setExtractedReports([]);
  };

  const handleAreaChange = (reportIndex, rowIndex, value) => {
    setExtractedReports((prev) => prev.map((report, index) => (
      index === reportIndex
        ? {
            ...report,
            variables: report.variables.map((row, index) => (
              index === rowIndex ? { ...row, area: value === "" ? null : value } : row
            )),
          }
        : report
    )));
  };
  const handleSave = async () => {
    if (isUploading || isSaving) return;
    const reports = extractedReports.filter((report) =>
      !report.error && Array.isArray(report.variables) && report.variables.length > 0
    );
    if (reports.length === 0) {
      toast.error("Extract a valid report before submitting.");
      return;
    }

    setIsSaving(true);
    try {
      const result = await saveReports(reports);
      toast.success(result.message || "Reports received.");
    } catch (error) {
      toast.error(error.message);
    } finally {
      setIsSaving(false);
    }
  };

  const handleExtractSubmit = async (e) => {
    e.preventDefault();
    if (isUploading || isSaving) return;
    if (selectedFiles.length === 0) {
      toast.error("Select a PDF report first.");
      return;
    }

    setIsUploading(true);
    setExtractedReports([]);
    const reports = [];
    try {
      // /upload accepts a single PDF. Keep each report and its rows separate.
      for (const file of selectedFiles) {
        try {
          // extractPdf parses response.json() and validates the variables array.
          const data = await extractPdf(file);
          reports.push({ filename: file.name, variables: data.variables });
        } catch (error) {
          reports.push({ filename: file.name, error: error.message });
          toast.error(`${file.name}: ${error.message}`);
        }
        setExtractedReports([...reports]);
      }

      const succeeded = reports.filter((report) => !report.error).length;
      if (succeeded > 0) {
        toast.success(`Extracted ${succeeded} of ${selectedFiles.length} report(s).`);
      }
    } finally {
      setIsUploading(false);
    }
  };


    return (
        <>
        <div  className="app">
            <Navbar />
            <div className="fade-in">
            {/* <div 
                style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                padding: "10px 14px",
                background: "var(--color-bg-secondary)",
                borderRadius: "var(--radius-md)",
                border: "1px solid var(--color-border)",
                marginBottom: 20
                }}
            >
                <span style={{ fontSize: 13, fontWeight: 500 }}>
                Selected Requisition: <strong>{selectedPrNumber}</strong>
                </span>
                <button 
                className="btn btn-ghost" 
                onClick={() => setStep(1)}
                style={{ height: "auto", padding: "4px 8px", fontSize: 12, minHeight: "auto" }}
                >
                Change
                </button>
            </div> */}

            <form onSubmit={handleExtractSubmit}>
                <div 
                onDragEnter={handleDrag}
                onDragOver={handleDrag}
                onDragLeave={handleDrag}
                onDrop={handleDrop}
                onClick={triggerFileSelect}
                style={{
                    border: isDragActive ? "2px dashed var(--color-accent)" : "2px dashed var(--color-border)",
                    backgroundColor: isDragActive ? "var(--color-accent-muted)" : "var(--color-bg-secondary)",
                    borderRadius: "var(--radius-lg)",
                    padding: "40px 20px",
                    textAlign: "center",
                    cursor: "pointer",
                    transition: "all var(--transition-base)",
                    boxShadow: isDragActive ? "var(--shadow-glow)" : "none"
                }}
                >
                <input 
                    type="file" 
                    ref={fileInputRef}
                    name="file"
                    disabled={isUploading || isSaving} 
                    multiple 
                    accept=".pdf,application/pdf"
                    onChange={handleFileChange}
                    style={{ display: "none" }}
                />
                <UploadCloud size={48} style={{ color: "var(--color-accent)", marginBottom: 12, opacity: 0.8 }} />
                <p style={{ fontWeight: 600, fontSize: 16, color: "var(--color-text-primary)", margin: "0 0 4px 0" }}>
                    Drag and drop your Dissolution Summary Report PDFs here
                </p>
                <p style={{ fontSize: 13, color: "var(--color-text-muted)", margin: 0 }}>
                    or click to browse your files (PDF format only, max 5 files, 5 MB per file)
                </p>
                </div>

                {selectedFiles.length > 0 && (
                <div style={{ marginTop: 24 }}>
                    <h3 style={{ fontSize: 14, fontWeight: 700, marginBottom: 12, color: "var(--color-text-primary)" }}>
                    Staged Files ({selectedFiles.length})
                    </h3>
                    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                    {selectedFiles.map((file, idx) => (
                        <div 
                        key={idx}
                        style={{
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "space-between",
                            padding: "10px 14px",
                            backgroundColor: "var(--color-bg-secondary)",
                            border: "1px solid var(--color-border)",
                            borderRadius: "var(--radius-md)"
                        }}
                        >
                        <div style={{ display: "flex", alignItems: "center", gap: 10, overflow: "hidden" }}>
                            <FileText size={16} style={{ color: "var(--color-accent)", flexShrink: 0 }} />
                            <span style={{ 
                            fontSize: 13, 
                            fontWeight: 500, 
                            color: "var(--color-text-primary)",
                            textOverflow: "ellipsis",
                            whiteSpace: "nowrap",
                            overflow: "hidden"
                            }}>
                            {file.name}
                            </span>
                            <span style={{ fontSize: 11, color: "var(--color-text-muted)", flexShrink: 0 }}>
                            ({(file.size / (1024 * 1024)).toFixed(2)} MB)
                            </span>
                        </div>
                        <button
                            type="button"
                            disabled={isUploading || isSaving}
                            aria-label={`Remove ${file.name}`}
                            className="btn btn-ghost"
                            onClick={(e) => {
                            e.stopPropagation();
                            removeFile(idx);
                            }}
                            style={{ padding: "4px 8px", minHeight: "auto", color: "var(--color-error)" }}
                        >
                            <Trash2 size={14} />
                        </button>
                        </div>
                    ))}
                    </div>
                </div>
                )}

                <div style={{
                display: "flex",
                justifyContent: "space-between",
                marginTop: 32,
                borderTop: "1px solid var(--color-border)",
                paddingTop: 20
                }}>
                {/* <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => setStep(1)}
                    disabled={isUploading}
                    style={{ display: "inline-flex", alignItems: "center", gap: 8 }}
                >
                    <ArrowLeft size={16} /> Back
                </button> */}
                
                <div style={{ display: "flex", gap: 12 }}>
                    {selectedFiles.length > 0 && (
                    <button
                        type="button"
                        className="btn btn-secondary"
                        onClick={() => { setSelectedFiles([]); setExtractedReports([]); }}
                        disabled={isUploading || isSaving}
                    >
                        Clear All
                    </button>
                    )}
                    <button
                    type="submit"
                    className="btn btn-primary"
                    disabled={selectedFiles.length === 0 || isUploading || isSaving}
                    style={{ display: "inline-flex", alignItems: "center", gap: 8 }}
                    >
                    {isUploading ? (
                        <>
                        <span className="loading-spinner" style={{ width: 14, height: 14, border: "2px solid white", borderTopColor: "transparent" }}></span>
                        Extracting data...
                        </>
                    ) : (
                        <>
                        <UploadCloud size={16} /> Upload & Extract
                        </>
                    )}
                    </button>
                </div>
                </div>
            </form>
            {extractedReports.length > 0 && (
              <section aria-label="Extraction results" aria-live="polite" style={{ marginTop: 32 }}>
                <h2 style={{ fontSize: 20, marginBottom: 16 }}>Extraction results</h2>
                {extractedReports.map((report, reportIndex) => (
                  <article className="card" key={reportIndex} style={{ marginBottom: 16, padding: 20 }}>
                    <h3 style={{ fontSize: 16, marginBottom: 12, overflowWrap: "anywhere" }}>{report.filename}</h3>
                    {report.error ? (
                      <p className="alert alert-error" role="alert">{report.error}</p>
                    ) : (
                      <>
                        <p style={{ fontSize: 13, marginBottom: 12 }}>{report.variables.length} rows extracted</p>
                        <div style={{ overflowX: "auto" }}>
                          <table style={{ width: "100%", borderCollapse: "collapse", textAlign: "left" }}>
                            <thead>
                              <tr>
                                <th scope="col" style={{ padding: 8 }}>Variable</th>
                                <th scope="col" style={{ padding: 8 }}>Inj</th>
                                <th scope="col" style={{ padding: 8 }}>Area</th>
                              </tr>
                            </thead>
                            <tbody>
                              {report.variables.map((row, rowIndex) => (
                                <tr key={rowIndex} style={{ borderTop: "1px solid var(--color-border)" }}>
                                  <td style={{ padding: 8 }}>{row.variable}</td>
                                  <td style={{ padding: 8 }}>{row.inj}</td>
                                  <td style={{ padding: 8 }}>
                                    <input
                                      type="text"
                                      inputMode="decimal"
                                      value={row.area ?? ""}
                                      onChange={(e) => handleAreaChange(reportIndex, rowIndex, e.target.value)}
                                      disabled={isUploading || isSaving}
                                      aria-label={`Area for ${report.filename}, row ${rowIndex + 1}, ${row.variable}`}
                                      style={{ padding: 8, width: "100%", minWidth: 120 }}
                                    />
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </>
                    )}
                  </article>
                ))}
                <div style={{display:"flex", flexDirection:"row-reverse",margin:"1% 8%"}}>
                <button
                        type="button"
                        className="btn btn-primary"
                        onClick={ handleSave }
                        disabled={isUploading || isSaving || !extractedReports.some((report) =>
                          !report.error && Array.isArray(report.variables) && report.variables.length > 0
                        )}
                    >
                        {isSaving ? "Submitting reports..." : "Make Calculation sheet"}
                    </button>
                    </div>
              </section>
            )}
            </div>
            
        </div>
        </>
  )
}

export default UploadPage
