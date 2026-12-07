const form = document.querySelector("#research-form");
const id = document.querySelector("#experiment-id");
const token = document.querySelector("#experiment-token");
const output = document.querySelector("#research-result");
const buttons = [...form.querySelectorAll("button")];

form.addEventListener("submit", event => event.preventDefault());
for (const button of buttons) {
  button.addEventListener("click", async () => {
    const action = button.dataset.action;
    if (action === "invalidate" && !window.confirm("Invalidate this experiment's confirmatory eligibility?")) return;
    const root = "/research/experiments";
    const experiment = root + "/" + encodeURIComponent(id.value.trim());
    const create = action === "create";
    const status = action === "status";
    const options = {method: status ? "GET" : "POST", headers: {}};
    if (!create) options.headers.Authorization = "Bearer " + token.value;
    if (create || ["explore", "freeze", "evaluate"].includes(action)) {
      const data = new FormData();
      const file = form.elements.file.files[0];
      if (file) data.append("file", file);
      if (create) {
        for (const name of ["target", "task", "seed", "group", "time", "selector"]) {
          if (form.elements[name].value) data.append(name, form.elements[name].value);
        }
        for (const column of form.elements.exclude.value.split(",").map(value => value.trim()).filter(Boolean)) {
          data.append("exclude", column);
        }
      }
      options.body = data;
    }
    buttons.forEach(control => { control.disabled = true; });
    output.textContent = "Working…";
    try {
      const response = await fetch(create ? root : (status ? experiment : experiment + "/" + action), options);
      const result = await response.json();
      if (!response.ok) throw new Error(JSON.stringify(result.detail ?? result));
      if (create) {
        id.value = result.experiment;
        token.value = result.credential;
        delete result.credential;
      }
      if (action === "export") {
        const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], {type: "application/json"}));
        const link = document.createElement("a");
        link.href = url;
        link.download = "research-experiment.json";
        link.click();
        window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      }
      output.textContent = action === "export" ? "Manifest downloaded." : JSON.stringify(result, null, 2);
    } catch (error) {
      output.textContent = error.message;
    } finally {
      buttons.forEach(control => { control.disabled = false; });
    }
  });
}
