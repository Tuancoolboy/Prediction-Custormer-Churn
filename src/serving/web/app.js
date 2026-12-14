const fields = {
  profile: [
    ["gender", "Giới tính", ["Male", "Female"], "Male"],
    ["SeniorCitizen", "Người cao tuổi", [["0", "Không"], ["1", "Có"]], "0"],
    ["Partner", "Có bạn đời", ["No", "Yes"], "No"],
    ["Dependents", "Có người phụ thuộc", ["No", "Yes"], "No"]
  ],
  service: [
    ["PhoneService", "Dịch vụ điện thoại", ["Yes", "No"], "Yes"],
    ["MultipleLines", "Nhiều đường dây", ["No", "Yes", "No phone service"], "No"],
    ["InternetService", "Dịch vụ internet", ["DSL", "Fiber optic", "No"], "DSL"],
    ...["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"].map((key) => [
      key,
      { OnlineSecurity: "Bảo mật trực tuyến", OnlineBackup: "Sao lưu trực tuyến", DeviceProtection: "Bảo vệ thiết bị", TechSupport: "Hỗ trợ kỹ thuật", StreamingTV: "Truyền hình trực tuyến", StreamingMovies: "Phim trực tuyến" }[key],
      ["No", "Yes", "No internet service"], "No"
    ])
  ],
  billing: [
    ["Contract", "Loại hợp đồng", ["Month-to-month", "One year", "Two year"], "Month-to-month"],
    ["PaperlessBilling", "Hóa đơn điện tử", ["Yes", "No"], "Yes"],
    ["PaymentMethod", "Phương thức thanh toán", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], "Electronic check"]
  ]
};

const optionLabels = {
  Yes: "Có", No: "Không", Male: "Nam", Female: "Nữ",
  "No phone service": "Không có dịch vụ điện thoại",
  "No internet service": "Không có dịch vụ internet",
  "Fiber optic": "Cáp quang", "Month-to-month": "Theo tháng",
  "One year": "Một năm", "Two year": "Hai năm",
  "Electronic check": "Séc điện tử", "Mailed check": "Séc qua thư",
  "Bank transfer (automatic)": "Chuyển khoản tự động",
  "Credit card (automatic)": "Thẻ tín dụng tự động"
};

function renderFields(target, items) {
  const host = document.getElementById(target);
  for (const [name, label, options, selected] of items) {
    const wrapper = document.createElement("label");
    wrapper.className = "field";
    wrapper.append(document.createTextNode(label));
    const select = document.createElement("select");
    select.name = name;
    select.required = true;
    for (const item of options) {
      const [value, text] = Array.isArray(item) ? item : [item, item];
      const option = new Option(optionLabels[text] || text, value, false, value === selected);
      select.add(option);
    }
    wrapper.append(select);
    host.append(wrapper);
  }
}

renderFields("profile-fields", fields.profile);
renderFields("service-fields", fields.service);
renderFields("billing-fields", fields.billing);

const internetServices = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"];
function syncServiceChoices() {
  const noPhone = form.elements.PhoneService.value === "No";
  const lines = form.elements.MultipleLines;
  if (noPhone) lines.value = "No phone service";
  else if (lines.value === "No phone service") lines.value = "No";
  lines.disabled = noPhone;

  const noInternet = form.elements.InternetService.value === "No";
  for (const name of internetServices) {
    const select = form.elements[name];
    if (noInternet) select.value = "No internet service";
    else if (select.value === "No internet service") select.value = "No";
    select.disabled = noInternet;
  }
}

const form = document.getElementById("customer-form");
const button = document.getElementById("submit-button");
const errorBox = document.getElementById("result-error");
const resultData = document.getElementById("result-data");
const resultEmpty = document.getElementById("result-empty");
form.elements.PhoneService.addEventListener("change", syncServiceChoices);
form.elements.InternetService.addEventListener("change", syncServiceChoices);
syncServiceChoices();

async function checkModel() {
  const status = document.getElementById("model-status");
  try {
    const response = await fetch("/ready");
    if (!response.ok) throw new Error("Model unavailable");
    const data = await response.json();
    status.textContent = `Mô hình sẵn sàng · v${data.model_version}`;
  } catch {
    status.textContent = "Mô hình chưa sẵn sàng";
    status.parentElement.classList.add("offline");
  }
}
checkModel();

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.hidden = true;
  button.disabled = true;
  button.innerHTML = 'Đang phân tích <span aria-hidden="true">…</span>';
  const values = Object.fromEntries(new FormData(form));
  if (form.elements.PhoneService.value === "No") values.MultipleLines = "No phone service";
  if (form.elements.InternetService.value === "No") {
    for (const name of internetServices) values[name] = "No internet service";
  }
  const payload = {
    ...values,
    tenure: Number(values.tenure),
    MonthlyCharges: Number(values.MonthlyCharges),
    TotalCharges: values.TotalCharges === "" ? null : Number(values.TotalCharges),
    SeniorCitizen: Number(values.SeniorCitizen)
  };
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    if (!response.ok) {
      let detail = "Không thể dự đoán lúc này. Vui lòng thử lại.";
      if (response.status === 503) detail = "Mô hình chưa sẵn sàng. Vui lòng khởi chạy pipeline huấn luyện trước.";
      if (response.status === 422) detail = "Thông tin nhập chưa hợp lệ. Vui lòng kiểm tra lại các trường.";
      throw new Error(detail);
    }
    const result = await response.json();
    const risk = result.prediction === 1;
    document.getElementById("score").textContent = `${(result.churn_probability * 100).toFixed(1)}%`;
    document.getElementById("meter-fill").style.width = `${Math.min(100, Math.max(0, result.churn_probability * 100))}%`;
    const badge = document.getElementById("risk-badge");
    badge.textContent = risk ? "Rủi ro rời bỏ cao" : "Rủi ro rời bỏ thấp";
    badge.className = `risk-badge ${risk ? "high" : "low"}`;
    document.getElementById("result-copy").textContent = risk
      ? "Xác suất vượt ngưỡng phân loại của mô hình. Có thể ưu tiên xem xét khách hàng này."
      : "Xác suất dưới ngưỡng phân loại của mô hình. Tiếp tục theo dõi khi có dữ liệu mới.";
    document.getElementById("threshold").textContent = `${(result.threshold * 100).toFixed(0)}%`;
    document.getElementById("version").textContent = result.model_version;
    resultData.hidden = false;
    resultEmpty.hidden = true;
    document.querySelector(".result-panel").classList.toggle("has-high-risk", risk);
    if (window.innerWidth < 1100) document.querySelector(".result-panel").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    errorBox.textContent = error.message || "Không thể kết nối đến API.";
    errorBox.hidden = false;
  } finally {
    button.disabled = false;
    button.innerHTML = 'Phân tích rủi ro <span aria-hidden="true">→</span>';
  }
});
