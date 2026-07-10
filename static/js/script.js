document.addEventListener("DOMContentLoaded", function () {

    const form = document.querySelector("form");

    if (!form) return;

    form.addEventListener("submit", function (e) {

        const age = parseFloat(document.getElementsByName("age")[0].value);

        const attendance = parseFloat(document.getElementsByName("attendance")[0].value);

        const midterm = parseFloat(document.getElementsByName("midterm")[0].value);

        const finalScore = parseFloat(document.getElementsByName("final")[0].value);

        const assignments = parseFloat(document.getElementsByName("assignments")[0].value);

        const projects = parseFloat(document.getElementsByName("projects")[0].value);

        const studyHours = parseFloat(document.getElementsByName("study_hours")[0].value);

        if (age < 15 || age > 35) {

            alert("Age should be between 15 and 35.");

            e.preventDefault();

            return;

        }

        if (attendance < 0 || attendance > 100) {

            alert("Attendance should be between 0 and 100.");

            e.preventDefault();

            return;

        }

        if (midterm < 0 || midterm > 100) {

            alert("Midterm Score should be between 0 and 100.");

            e.preventDefault();

            return;

        }

        if (finalScore < 0 || finalScore > 100) {

            alert("Final Score should be between 0 and 100.");

            e.preventDefault();

            return;

        }

        if (assignments < 0 || assignments > 100) {

            alert("Assignments Average should be between 0 and 100.");

            e.preventDefault();

            return;

        }

        if (projects < 0 || projects > 100) {

            alert("Projects Score should be between 0 and 100.");

            e.preventDefault();

            return;

        }

        if (studyHours < 0 || studyHours > 80) {

            alert("Study Hours should be between 0 and 80 per week.");

            e.preventDefault();

            return;

        }

    });

});