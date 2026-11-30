"""Exercise the installed web app over HTTP with isolated patient and doctor sessions."""

import os
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import Browser, Page, expect, sync_playwright


@pytest.fixture
def browser(live_workflow):
    with sync_playwright() as playwright:
        executable = os.getenv("VITRAPULSE_CHROMIUM")
        mac_chrome = Path(
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        )
        if not executable and mac_chrome.is_file():
            executable = str(mac_chrome)
        instance = playwright.chromium.launch(executable_path=executable, headless=True)
        try:
            yield instance
        finally:
            instance.close()


def sign_in(browser: Browser, workflow: dict, identity: str) -> Page:
    page = browser.new_page()
    page.set_default_timeout(15000)
    page.goto(workflow["base_url"])
    page.get_by_text("Use an access token", exact=True).click()
    page.get_by_label("Access token").fill(workflow["tokens"][identity])
    page.get_by_role("button", name="Sign in with token").click()
    heading = (
        "My recordings" if identity.startswith("patient") else "Assigned recordings"
    )
    expect(page.get_by_role("heading", name=heading)).to_be_visible()
    return page


def open_account_menu(page: Page) -> None:
    page.locator("#account-menu-toggle").click()


def test_email_registration_and_login(live_workflow, browser):
    from vitrapulse.service.accounts import invite_doctor

    password = "synthetic long passphrase"
    with live_workflow["store"].connect() as db:
        invitation = invite_doctor(db, "doctor@example.test")

    for role, heading in (
        ("Patient", "My recordings"),
        ("Doctor", "Assigned recordings"),
    ):
        email = role.lower() + "@example.test"
        page = browser.new_page(viewport={"width": 390, "height": 844})
        page.goto(live_workflow["base_url"])
        page.get_by_role("button", name="Create an account").click()
        page.get_by_role("radio", name=role, exact=True).check()
        if role == "Doctor":
            page.get_by_label("Doctor invitation code").fill(invitation)
        page.get_by_label("Email address").fill(email)
        page.get_by_label("Password", exact=True).fill(password)
        page.get_by_role("button", name="Show password").click()
        expect(page.get_by_label("Password", exact=True)).to_have_attribute(
            "type", "text"
        )
        name = page.get_by_label("Full name")
        create_account = page.get_by_role("button", name="Create account", exact=True)
        create_account.click()
        assert name.evaluate("input => input.validity.valueMissing")
        expect(name).to_be_focused()
        name.fill("  ")
        create_account.click()
        expect(page.get_by_role("alert")).to_have_text("Enter your full name.")
        name.fill(f"Test {role}")
        create_account.click()
        expect(page.get_by_role("heading", name=heading)).to_be_visible()
        expect(page.locator("#account-name")).to_have_text(f"Test {role}")
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        page.reload()
        expect(page.get_by_role("heading", name=heading)).to_be_visible()
        open_account_menu(page)
        page.get_by_role("button", name="Sign out").click()
        page.get_by_label("Email address").fill(email)
        page.get_by_label("Password", exact=True).fill("wrong password")
        page.get_by_role("button", name="Sign in", exact=True).click()
        expect(page.get_by_text("Email or password is incorrect.")).to_be_visible()
        page.get_by_label("Password", exact=True).fill(password)
        page.get_by_role("button", name="Sign in", exact=True).click()
        expect(page.get_by_role("heading", name=heading)).to_be_visible()


def test_home_preview_and_theme(live_workflow, browser):
    page = browser.new_page(
        viewport={"width": 390, "height": 844}, color_scheme="light"
    )
    page.goto(live_workflow["base_url"])
    preview = page.get_by_role("group", name="Explore the review workflow")
    preview.get_by_role("button", name="Report", exact=False).click()
    expect(page.locator(".demo-info")).to_contain_text("Signed report")
    preview.get_by_role("button", name="Review", exact=False).click()
    expect(page.locator(".demo-info")).to_contain_text("Doctor review")
    page.get_by_role("button", name="Pause animation").click()
    expect(page.locator(".pulse-demo")).to_have_class("pulse-demo paused")
    page.get_by_role("button", name="Play animation").click()
    expect(page.locator(".pulse-demo")).to_have_class("pulse-demo")
    page.locator("#theme-toggle").click()
    expect(page.locator("html")).to_have_attribute("data-theme", "dark")
    page.reload()
    expect(page.locator("html")).to_have_attribute("data-theme", "dark")
    page.get_by_role("button", name="Create an account").click()
    expect(page.locator("html")).to_have_attribute("data-theme", "dark")
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    page.locator("#theme-toggle").click()
    expect(page.locator("html")).to_have_attribute("data-theme", "light")
    page.close()


@pytest.mark.parametrize("role", ["patient", "doctor"])
def test_workspace_settings(live_workflow, browser, role):
    from vitrapulse.service.accounts import set_credentials

    client = live_workflow["client"]
    identity = client.get(
        "/api/me", headers={"Authorization": "Bearer " + live_workflow["tokens"][role]}
    ).json()["id"]
    password = "synthetic long passphrase"
    with live_workflow["store"].connect() as db:
        set_credentials(db, identity, f"{role}@example.test", password)
    page = sign_in(browser, live_workflow, role)
    page.set_viewport_size({"width": 390, "height": 844})
    menu = page.locator("#account-menu-toggle")
    settings = page.get_by_role("button", name="Settings", exact=True)
    theme = page.locator("#theme-toggle")
    expect(settings).to_be_hidden()
    menu.press("Enter")
    expect(menu).to_have_attribute("aria-expanded", "true")
    expect(settings).to_be_visible()
    expect(theme).to_be_hidden()
    page.keyboard.press("Tab")
    expect(settings).to_be_focused()
    settings.press("Escape")
    expect(menu).to_be_focused()
    expect(settings).to_be_hidden()
    open_account_menu(page)
    page.get_by_role("heading", level=1).click()
    expect(settings).to_be_hidden()
    open_account_menu(page)
    settings.click()
    expect(page.get_by_role("heading", name="Settings", exact=True)).to_be_visible()
    appearance = page.get_by_role("region", name="Appearance")
    expect(appearance.locator("#theme-toggle")).to_be_visible()
    expect(page.get_by_label("Email address")).to_have_value(f"{role}@example.test")
    page.get_by_label("Full name").fill("Test User")
    page.get_by_label("Email address").fill(f"new-{role}@example.test")
    page.locator("#profile-form").get_by_label("Current password", exact=True).fill(
        password
    )
    page.get_by_role("button", name="Save changes").click()
    expect(page.get_by_text("Your changes have been saved.")).to_be_visible()
    expect(page.locator("#account-name")).to_have_text("Test User")
    theme.click()
    expect(page.locator("html")).to_have_attribute("data-theme", "dark")
    page.reload()
    expect(page.get_by_label("Full name")).to_have_value("Test User")
    expect(page.get_by_label("Email address")).to_have_value(f"new-{role}@example.test")
    expect(page.locator("html")).to_have_attribute("data-theme", "dark")
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    page.get_by_role("button", name="Back to workspace").click()
    expect(
        page.get_by_role(
            "heading",
            name="My recordings" if role == "patient" else "Assigned recordings",
        )
    ).to_be_visible()
    expect(page.locator("html")).to_have_attribute("data-theme", "dark")
    expect(theme).to_be_hidden()
    open_account_menu(page)
    settings.click()
    page.get_by_role("button", name="Delete account", exact=True).click()
    dialog = page.get_by_role("dialog")
    dialog.get_by_role("button", name="Cancel").click()
    expect(dialog).not_to_be_visible()
    page.get_by_role("button", name="Delete account", exact=True).click()
    dialog.get_by_label("Current password").fill(password)
    dialog.get_by_role("button", name="Confirm deletion").click()
    expect(page.get_by_text("Your account has been deleted.")).to_be_visible()
    expect(menu).to_be_hidden()
    expect(theme).to_be_visible()
    expect(page.locator("html")).to_have_attribute("data-theme", "dark")
    page.reload()
    expect(page.get_by_role("heading", name="Sign in", exact=True)).to_be_visible()
    page.close()


def select_assigned_doctor(page: Page) -> None:
    reviewer = page.get_by_label("Reviewing doctor", exact=True)
    expect(reviewer).to_be_enabled()
    reviewer.select_option(
        value=reviewer.locator("option")
        .filter(has_text="(assigned doctor)")
        .get_attribute("value")
    )


def upload(page: Page, files: list[Path]) -> str:
    reviewer = page.get_by_label("Reviewing doctor", exact=True)
    expect(reviewer).to_be_enabled()
    if not reviewer.input_value():
        select_assigned_doctor(page)
    page.get_by_label("Choose files").set_input_files(files)
    page.get_by_role("button", name="Upload recording").click()
    expect(page.get_by_role("heading", name="Received", exact=True)).to_be_visible()
    return parse_qs(urlsplit(page.url).query)["recording"][0]


def view_case(page: Page, recording: str) -> None:
    page.get_by_role("button", name="Refresh").click()
    page.get_by_role("link", name=f"ECG {recording}", exact=False).click()
    expect(page.get_by_role("img")).to_have_count(12)
    expect(page.get_by_role("button", name="Show scores")).to_be_enabled()


def payload_keys(payload):
    if isinstance(payload, dict):
        for key, item in payload.items():
            yield key
            yield from payload_keys(item)
    elif isinstance(payload, list):
        for item in payload:
            yield from payload_keys(item)


def test_patient_must_select_reviewing_doctor(live_workflow, browser):
    patient = sign_in(browser, live_workflow, "patient")
    reviewer = patient.get_by_label("Reviewing doctor", exact=True)
    submit = patient.get_by_role("button", name="Upload recording")
    expect(reviewer).to_be_enabled()
    expect(reviewer).to_have_value("")
    patient.get_by_label("Choose files").set_input_files(live_workflow["files"])
    expect(submit).to_be_disabled()
    select_assigned_doctor(patient)
    expect(submit).to_be_enabled()
    reviewer.select_option("")
    expect(submit).to_be_disabled()

    patient.route(
        "**/api/doctors",
        lambda route: route.fulfill(json={"doctors": [], "assigned_doctor_id": None}),
    )
    patient.get_by_role("button", name="Refresh").click()
    expect(
        patient.get_by_text("No doctors available. Select Refresh to try again.")
    ).to_be_visible()
    expect(reviewer).to_be_disabled()
    expect(submit).to_be_disabled()
    patient.unroute("**/api/doctors")
    patient.get_by_role("button", name="Refresh").click()
    expect(reviewer).to_be_enabled()
    expect(submit).to_be_disabled()
    select_assigned_doctor(patient)
    upload(patient, live_workflow["files"])


def test_patient_toolbar_and_file_picker(live_workflow, browser):
    patient = sign_in(browser, live_workflow, "patient")
    toolbar = patient.get_by_role("navigation", name="Workspace navigation")
    records = toolbar.get_by_role("button", name="Records")
    upload_ecg = toolbar.get_by_role("button", name="Upload ECG")
    history = patient.get_by_role("region", name="Recording history")
    upload_card = patient.get_by_role("region", name="Upload an ECG")
    picker = upload_card.get_by_label("Choose files")

    for width in (1280, 390):
        patient.set_viewport_size({"width": width, "height": 700})
        records.click()
        expect(records).to_have_attribute("aria-current", "location")
        expect(history).to_have_attribute("data-nav-current", "")
        expect(history).to_be_focused()
        expect(history).to_be_in_viewport()
        upload_ecg.click()
        expect(upload_ecg).to_have_attribute("aria-current", "location")
        expect(upload_card).to_have_attribute("data-nav-current", "")
        expect(picker).to_be_focused()
        expect(picker).to_be_in_viewport()

    with patient.expect_file_chooser() as chooser:
        picker.click()
    chooser.value.set_files(live_workflow["files"])
    filenames = upload_card.get_by_role("list", name="Selected files")
    expect(filenames.get_by_role("listitem")).to_have_text(
        ["synthetic.hea", "synthetic.dat"]
    )
    records.click()
    upload_ecg.click()
    expect(filenames.get_by_role("listitem")).to_have_count(2)

    open_account_menu(patient)
    patient.get_by_role("button", name="Settings").click()
    expect(patient.get_by_role("heading", name="Settings")).to_be_visible()
    upload_ecg.click()
    expect(picker).to_be_focused()


def test_doctor_toolbar_opens_first_visible_case(live_workflow, browser):
    doctor = sign_in(browser, live_workflow, "doctor")
    toolbar = doctor.get_by_role("navigation", name="Workspace navigation")
    queue_button = toolbar.get_by_role("button", name="Queue", exact=True)
    review_button = toolbar.get_by_role("button", name="Recording review")
    queue = doctor.get_by_role("navigation", name="Assigned recordings")
    review = doctor.get_by_role("region", name="Recording review")

    review_button.click()
    expect(queue).to_be_focused()
    expect(queue.get_by_text("No recordings yet.")).to_be_visible()

    patient = sign_in(browser, live_workflow, "patient")
    waiting = upload(patient, live_workflow["files"])
    live_workflow["work"]()
    patient.get_by_role("button", name="Refresh").click()
    expect(patient.get_by_role("heading", name="Waiting for doctor")).to_be_visible()
    received = upload(patient, live_workflow["files"])
    assert received != waiting
    queue.get_by_role("button", name="Refresh").click()
    queue.get_by_role("checkbox", name="Waiting for doctor (1)").check()
    expect(
        queue.get_by_role("link", name=f"ECG {received}", exact=False)
    ).to_have_count(0)

    review_button.click()
    expect(review.get_by_role("heading", name=f"ECG {waiting}")).to_be_visible()
    expect(review).to_be_focused()
    assert parse_qs(urlsplit(doctor.url).query)["recording"] == [waiting]

    findings = review.get_by_label("Findings")
    findings.fill("Unsaved fixture findings")
    for width in (1280, 390):
        doctor.set_viewport_size({"width": width, "height": 700})
        queue_button.click()
        expect(queue_button).to_have_attribute("aria-current", "location")
        expect(queue).to_be_focused()
        expect(queue).to_be_in_viewport()
        review_button.click()
        expect(review_button).to_have_attribute("aria-current", "location")
        expect(review).to_be_focused()
        expect(review.get_by_role("heading", name=f"ECG {waiting}")).to_be_in_viewport()
        expect(findings).to_have_value("Unsaved fixture findings")


def test_patient_selects_reviewer_and_doctor_hides_signed_reports(
    live_workflow, browser
):
    from vitrapulse.service.accounts import set_credentials

    selected_email = "reviewer@example.test"
    client = live_workflow["client"]
    selected = client.get(
        "/api/me",
        headers={"Authorization": "Bearer " + live_workflow["tokens"]["doctor2"]},
    ).json()["id"]
    with live_workflow["store"].connect() as db:
        set_credentials(db, selected, selected_email, "synthetic long passphrase")
        db.execute(
            "UPDATE app_user SET display_name=%s WHERE id=%s",
            ("Test Reviewer", selected),
        )

    patient = sign_in(browser, live_workflow, "patient")
    patient.set_viewport_size({"width": 390, "height": 844})
    reviewer = patient.get_by_label("Reviewing doctor", exact=True)
    reviewer_label = "Test Reviewer · " + selected_email
    reviewer.select_option(label=reviewer_label)
    recording = upload(patient, live_workflow["files"])
    expect(patient.get_by_text("Reviewing doctor: " + reviewer_label)).to_be_visible()
    assert live_workflow["work"]()
    patient.get_by_role("link", name="VitraPulse home").click()
    expect(patient).to_have_url(live_workflow["base_url"] + "/")
    reviewer.select_option(label=reviewer_label)
    unsigned = upload(patient, live_workflow["files"])

    default = sign_in(browser, live_workflow, "doctor")
    expect(default.get_by_text("No recordings yet.")).to_be_visible()
    doctor = sign_in(browser, live_workflow, "doctor2")
    view_case(doctor, recording)
    signed_link = doctor.get_by_role("link", name=f"ECG {recording}", exact=False)
    unsigned_link = doctor.get_by_role("link", name=f"ECG {unsigned}", exact=False)
    hide = doctor.get_by_role("checkbox", name="Hide signed reports")
    hide.check()
    expect(signed_link).to_be_visible()
    doctor.get_by_label("Findings", exact=True).fill("Signed fixture findings.")
    doctor.get_by_role("button", name="Sign and release").click()
    expect(doctor.get_by_text("Signed report released", exact=False)).to_be_visible()
    expect(signed_link).to_have_count(0)
    expect(unsigned_link).to_be_visible()
    doctor.reload()
    expect(hide).to_be_checked()
    expect(unsigned_link).to_be_visible()
    expect(signed_link).to_have_count(0)
    hide.uncheck()
    expect(signed_link).to_be_visible()
    patient.get_by_role("button", name="Refresh").click()
    patient.get_by_role("button", name="View signed report").click()
    report = patient.get_by_role("region", name="Signed report")
    expect(report.get_by_text("Signed fixture findings.")).to_be_visible()
    expect(report.get_by_text("Signed by Test Reviewer", exact=True)).to_be_visible()
    expect(report.locator("time")).to_be_visible()


def test_browser_release_with_original_and_explanation(live_workflow, browser):
    patient = sign_in(browser, live_workflow, "patient")
    doctor = sign_in(browser, live_workflow, "doctor")
    patient_packets = []

    def capture(response):
        if urlsplit(response.url).path.startswith("/api/"):
            patient_packets.append((urlsplit(response.url).path, response.json()))

    patient.on("response", capture)
    recording = upload(patient, live_workflow["files"])
    live_workflow["work"]()
    patient.get_by_role("button", name="Refresh").click()
    expect(patient.get_by_role("heading", name="Waiting for doctor")).to_be_visible()

    doctor_paths = []
    doctor.on("request", lambda req: doctor_paths.append(urlsplit(req.url).path))
    view_case(doctor, recording)
    for lead in ("I", "II", "III", "V1", "V6"):
        expect(
            doctor.get_by_role("img", name=f"Original lead {lead},", exact=False)
        ).to_be_visible()
    expect(doctor.locator("figcaption").first).to_contain_text("100 Hz")
    doctor.set_viewport_size({"width": 1440, "height": 900})
    panels = doctor.locator(".review-panels")
    wave, report = panels.locator(":scope > *").all()
    assert wave.bounding_box()["x"] < report.bounding_box()["x"]
    stack = doctor.get_by_role("button", name="Stack findings")
    stack.click()
    expect(stack).to_have_attribute("aria-pressed", "true")
    assert wave.bounding_box()["x"] == report.bounding_box()["x"]
    stack.click()
    expect(stack).to_have_attribute("aria-pressed", "false")
    doctor.set_viewport_size({"width": 390, "height": 844})
    expect(stack).to_be_hidden()
    assert wave.bounding_box()["x"] == report.bounding_box()["x"]
    doctor.get_by_role("button", name="Expand lead V6", exact=True).click()
    expect(doctor.get_by_role("img")).to_have_count(1)
    doctor.get_by_role("button", name="Return to all leads").click()
    expect(doctor.get_by_role("img")).to_have_count(12)
    doctor.get_by_label("Time window").select_option("2")
    doctor.get_by_label("Start time").fill("1")
    doctor.get_by_label("Voltage per division").select_option("2")
    expect(doctor.locator("#axes")).to_contain_text("1.00–3.00 s")
    expect(doctor.locator("#axes")).to_contain_text("2 mV/div")
    assert not any(path.endswith(("/scores", "/explanations")) for path in doctor_paths)
    doctor.get_by_role("button", name="Show scores").click()
    expect(doctor.get_by_role("table", name="Model scores")).to_be_visible()
    assert doctor.locator("td.flagged").count() >= 2
    doctor.emulate_media(color_scheme="light")
    expect(doctor.locator("html")).to_have_attribute("data-theme", "light")
    originals = doctor.locator("canvas").evaluate_all(
        "(canvases) => canvases.map(c => c.toDataURL())"
    )
    doctor.emulate_media(color_scheme="dark")
    expect(doctor.locator("html")).to_have_attribute("data-theme", "dark")
    assert originals != doctor.locator("canvas").evaluate_all(
        "(canvases) => canvases.map(c => c.toDataURL())"
    )
    doctor.emulate_media(color_scheme="light")
    expect(doctor.locator("html")).to_have_attribute("data-theme", "light")
    assert originals == doctor.locator("canvas").evaluate_all(
        "(canvases) => canvases.map(c => c.toDataURL())"
    )
    doctor.get_by_role("button", name="Explain MI", exact=True).click()
    expect(doctor.get_by_text("MI attribution", exact=False)).to_be_visible(
        timeout=30000
    )
    overlays = doctor.locator("canvas").evaluate_all(
        "(canvases) => canvases.map(c => c.toDataURL())"
    )
    assert overlays != originals
    doctor.get_by_role("button", name="Hide overlay").click()
    assert originals == doctor.locator("canvas").evaluate_all(
        "(canvases) => canvases.map(c => c.toDataURL())"
    )

    doctor.get_by_label("Findings", exact=True).fill("Private fixture draft")
    open_account_menu(doctor)
    doctor.get_by_role("button", name="Settings", exact=True).click()
    doctor.get_by_role("button", name="Stay", exact=True).click()
    expect(doctor.get_by_label("Findings", exact=True)).to_have_value(
        "Private fixture draft"
    )
    open_account_menu(doctor)
    doctor.get_by_role("button", name="Sign out").click()
    doctor.get_by_role("button", name="Stay", exact=True).click()
    expect(doctor.get_by_label("Findings", exact=True)).to_have_value(
        "Private fixture draft"
    )
    doctor.get_by_role("button", name="Save draft", exact=True).click()
    expect(doctor.get_by_text("Draft saved.")).to_be_visible()
    patient.get_by_role("button", name="Refresh").click()
    expect(patient.get_by_role("button", name="Open signed report")).to_have_count(0)
    expect(patient.get_by_text("Private fixture draft")).to_have_count(0)
    assert patient_packets
    forbidden = {
        "findings",
        "draft",
        "scores",
        "predictions",
        "explanations",
        "quality",
        "thresholds",
        "logits",
        "overlay",
    }
    for path, payload in patient_packets:
        assert forbidden.isdisjoint(payload_keys(payload))
        assert not path.endswith(
            ("/draft", "/scores", "/original", "/explanations", "/report")
        )
        assert "Private fixture draft" not in str(payload)

    doctor.get_by_label("Findings", exact=True).fill(
        "Signed synthetic observation outside the target list."
    )
    doctor.get_by_role("button", name="Sign and release").click()
    expect(doctor.get_by_text("Signed report released", exact=False)).to_be_visible()
    patient.get_by_role("button", name="Refresh").click()
    expect(patient.get_by_role("heading", name="Report ready")).to_be_visible()
    patient.set_viewport_size({"width": 390, "height": 844})
    expect(patient.get_by_role("button", name="Open signed report")).to_be_in_viewport()
    patient.get_by_role("button", name="View signed report", exact=True).click()
    expect(
        patient.get_by_text("Signed synthetic observation outside the target list.")
    ).to_be_visible()

    # A second patient follows the ordinary report route with their own session.
    other = sign_in(browser, live_workflow, "patient2")
    denied = other.evaluate(
        """async id => {
      const response = await fetch('/api/recordings/' + id + '/report', {
        headers: {Authorization: 'Bearer ' + sessionStorage.getItem('vitrapulse.session')}
      });
      return [response.status, await response.text()];
    }""",
        recording,
    )
    assert denied[0] in (403, 404)
    assert "Signed synthetic observation" not in denied[1]
    other.goto(live_workflow["base_url"] + "/?recording=" + recording)
    expect(
        other.get_by_text("unavailable", exact=False).or_(
            other.get_by_text("do not have access", exact=False)
        )
    ).to_be_visible()
    expect(other.get_by_role("button", name="Open signed report")).to_have_count(0)


@pytest.mark.parametrize("repeat_area", ["#detail", "#records"])
def test_browser_repeat_and_assigned_queue(live_workflow, browser, repeat_area):
    patient = sign_in(browser, live_workflow, "patient")
    select_assigned_doctor(patient)
    submit = patient.get_by_role("button", name="Upload recording")
    expect(submit).to_be_disabled()
    patient.get_by_label("Choose files").set_input_files(live_workflow["files"][0])
    expect(patient.get_by_role("alert")).to_contain_text("Choose both")
    expect(submit).to_be_disabled()
    recording = upload(patient, live_workflow["files"])
    live_workflow["work"](paused=True)
    doctor = sign_in(browser, live_workflow, "doctor")
    view_case(doctor, recording)
    doctor.get_by_role("button", name="Show scores").click()
    expect(doctor.get_by_text("Scores unavailable", exact=False)).to_be_visible()
    doctor.get_by_role("button", name="Request repeat ECG").click()
    expect(
        doctor.get_by_role("status").filter(has_text="Repeat ECG requested.")
    ).to_be_visible()
    patient.get_by_role("button", name="Refresh").click()
    expect(patient.get_by_role("heading", name="Repeat ECG requested")).to_be_visible()
    expect(patient.get_by_role("button", name="Open signed report")).to_have_count(0)
    unassigned = sign_in(browser, live_workflow, "doctor2")
    expect(
        unassigned.get_by_role("link", name=f"ECG {recording}", exact=False)
    ).to_have_count(0)
    unassigned.goto(live_workflow["base_url"] + "/?recording=" + recording)
    expect(unassigned.get_by_role("alert")).to_be_visible()
    expect(unassigned.get_by_role("button", name="Sign and release")).to_have_count(0)
    expect(unassigned.get_by_role("img")).to_have_count(0)

    patient.set_viewport_size({"width": 390, "height": 844})
    patient.evaluate("""() => {
        window.repeatPickerOpened = false;
        HTMLInputElement.prototype.showPicker = function () {
            window.repeatPickerOpened = this.id === 'pair';
        };
    }""")
    repeat = patient.locator(repeat_area).get_by_role(
        "button", name="Upload repeat ECG"
    )
    patient.once("dialog", lambda dialog: dialog.dismiss())
    repeat.click()
    expect(repeat).to_be_enabled()
    patient.get_by_label("Choose files").set_input_files(live_workflow["files"])
    patient.once("dialog", lambda dialog: dialog.accept())
    repeat.click()
    expect(patient.get_by_text("No recordings yet.")).to_be_visible()
    expect(patient.get_by_label("Choose files")).to_be_focused()
    expect(patient.get_by_label("Choose files")).to_be_in_viewport()
    assert patient.evaluate("window.repeatPickerOpened")
    assert (
        patient.get_by_label("Choose files").evaluate("(input) => input.files.length")
        == 0
    )
    doctor.get_by_role("button", name="Refresh").click()
    expect(
        doctor.get_by_role("link", name=f"ECG {recording}", exact=False)
    ).to_have_count(0)
    replacement = upload(patient, live_workflow["files"])
    assert replacement != recording
    doctor.get_by_role("button", name="Refresh").click()
    expect(
        doctor.get_by_role("link", name=f"ECG {replacement}", exact=False)
    ).to_be_visible()


def test_browser_manual_release_after_worker_failure(live_workflow, browser):
    patient = sign_in(browser, live_workflow, "patient")
    recording = upload(patient, live_workflow["files"])
    live_workflow["work"](fail=True)
    doctor = sign_in(browser, live_workflow, "doctor")
    view_case(doctor, recording)
    doctor.get_by_role("button", name="Show scores").click()
    expect(doctor.get_by_text("Scores unavailable", exact=False)).to_be_visible()
    doctor.get_by_label("Findings", exact=True).fill(
        "Fixture report from manual review."
    )
    doctor.get_by_role("button", name="Sign and release").click()
    expect(doctor.get_by_text("Signed report released", exact=False)).to_be_visible()
    patient.get_by_role("button", name="Refresh").click()
    patient.get_by_role("button", name="Open signed report").click()
    report = patient.get_by_role("region", name="Signed report")
    expect(report.get_by_text("Fixture report from manual review.")).to_be_visible()
    expect(report.get_by_text("Signed by", exact=False)).to_have_count(0)
    expect(report.locator("time")).to_be_visible()


def test_unsaved_findings_and_queue_filter(live_workflow, browser):
    patient = sign_in(browser, live_workflow, "patient")
    recording = upload(patient, live_workflow["files"])
    live_workflow["work"]()
    doctor = sign_in(browser, live_workflow, "doctor")
    doctor.get_by_role("checkbox", name="Waiting for doctor (1)").check()
    view_case(doctor, recording)
    findings = doctor.get_by_label("Findings", exact=True)
    findings.fill("Draft retained during navigation")
    doctor.go_back()
    doctor.get_by_role("button", name="Stay", exact=True).click()
    expect(doctor).to_have_url(
        live_workflow["base_url"].rstrip("/") + "/?recording=" + recording
    )
    expect(findings).to_have_value("Draft retained during navigation")
    doctor.get_by_role("link", name="VitraPulse home").click()
    doctor.get_by_role("button", name="Save draft and continue").click()
    expect(
        doctor.get_by_text("Select an assigned recording to review.")
    ).to_be_visible()
    view_case(doctor, recording)
    expect(findings).to_have_value("Draft retained during navigation")
    findings.fill("Discard this edit")
    doctor.get_by_role("link", name="VitraPulse home").click()
    doctor.get_by_role("button", name="Discard changes").click()
    expect(
        doctor.get_by_text("Select an assigned recording to review.")
    ).to_be_visible()
    view_case(doctor, recording)
    expect(findings).to_have_value("Draft retained during navigation")


def test_patient_deletes_upload_waiting_for_review(live_workflow, browser):
    patient = sign_in(browser, live_workflow, "patient")
    recording = upload(patient, live_workflow["files"])
    assert live_workflow["work"]()
    patient.get_by_role("button", name="Refresh").click()
    expect(patient.get_by_role("heading", name="Waiting for doctor")).to_be_visible()
    doctor = sign_in(browser, live_workflow, "doctor")
    link = doctor.get_by_role("link", name=f"ECG {recording}", exact=False)
    expect(link).to_be_visible()
    remove = patient.get_by_role("button", name="Delete upload")
    patient.once("dialog", lambda dialog: dialog.dismiss())
    remove.click()
    expect(remove).to_be_enabled()
    patient.once("dialog", lambda dialog: dialog.accept())
    remove.click()
    expect(patient.get_by_text("No recordings yet.")).to_be_visible()
    doctor.get_by_role("button", name="Refresh").click()
    expect(link).to_have_count(0)
