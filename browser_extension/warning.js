const q = new URLSearchParams(location.search);
const target = q.get("u") || "";
document.getElementById("url").textContent = target;
document.getElementById("prob").textContent = (parseFloat(q.get("p") || "0") * 100).toFixed(1) + "%";
document.getElementById("why").textContent = q.get("why") || "-";
document.getElementById("back").onclick = () => history.length > 2 ? history.go(-2) : (location.href = "about:blank");
document.getElementById("go").onclick = () => {
  chrome.runtime.sendMessage({ type: "allow-once", url: target }, () => { location.href = target; });
};
